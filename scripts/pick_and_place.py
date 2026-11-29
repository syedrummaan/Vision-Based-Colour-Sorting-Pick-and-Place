#!/usr/bin/env python
import math
import xml.etree.ElementTree as ET

import numpy as np
import rospy
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, String
try:
    from gazebo_msgs.msg import ModelState, ModelStates
    from gazebo_msgs.srv import SetModelState
except ImportError:
    ModelState = ModelStates = SetModelState = None

# ---------------- arm geometry (from the robot's URDF) ----------------
AXIS_X = 0.012                 # joint1 axis, world x  (robot base is at x = 0)
BASE_Z = 0.40                  # table surface = robot base height
J2_Z = 0.017 + 0.0595          # joint2 height above the table
A = (0.024, 0.128)             # joint2 -> joint3 offset (x, z) in link3 frame
L2 = 0.124                     # joint3 -> joint4
L3 = 0.126                     # joint4 -> tool centre
L1 = math.hypot(*A)
BETA = math.atan2(A[1], A[0])

JOINTS = ["joint1", "joint2", "joint3", "joint4"]
FALLBACK_LIMITS = {"joint1": (-3.14, 3.14), "joint2": (-1.79, 1.57),
                   "joint3": (-1.57, 1.40), "joint4": (-1.70, 1.90)}   # only used if URDF cannot be read
LIMIT_MARGIN = 0.05

# ---------------- task settings ----------------
BUCKETS = {"red": (0.12, 0.20), "green": (0.21, 0.20), "blue": (0.30, 0.20)}
APPROACH_Z = 0.465             # tool height above the cube [m]; highest height where the tool can still point straight down
GRASP_Z = 0.435                # tool height when grasping the cube on the platform [m]
DROP_Z = 0.50                  # tool height when releasing above a bucket [m]
PARK = (0.0, -1.05, 0.35, 0.70)  # arm folded back, out of the camera's way
GRIP_OPEN, GRIP_CLOSE = 0.019, -0.010   # gripper joint targets (a 3 cm cube stops the fingers at about -0.006)


def rot(phi, a, b):
    return np.array([a * math.cos(phi) + b * math.sin(phi), -a * math.sin(phi) + b * math.cos(phi)])


def fk(q):
    t1, t2, t3, t4 = q
    j2 = np.array([0.0, J2_Z])
    j3 = j2 + rot(t2, *A)
    j4 = j3 + rot(t2 + t3, L2, 0)
    tool = j4 + rot(t2 + t3 + t4, L3, 0)
    return AXIS_X + tool[0] * math.cos(t1), tool[0] * math.sin(t1), BASE_Z + tool[1]


def ik(x, y, z, pitch, limits):
    """Joint angles that put the tool centre at (x, y, z) with tool pitch (pi/2 = pointing straight down)."""
    t1 = math.atan2(y, x - AXIS_X)
    r, zr = math.hypot(x - AXIS_X, y), z - BASE_Z
    tool = np.array([L3 * math.cos(pitch), -L3 * math.sin(pitch)])
    j4 = np.array([r, zr]) - tool - np.array([0.0, J2_Z])
    c = (float(j4 @ j4) - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    if abs(c) > 1:
        return None
    rel = -math.acos(c)                                   # elbow up
    a = math.atan2(j4[1], j4[0]) - math.atan2(L2 * math.sin(rel), L1 + L2 * math.cos(rel))
    b = a + rel
    t2, t3 = BETA - a, -b - (BETA - a)
    q = (t1, t2, t3, pitch - (t2 + t3))
    for v, n in zip(q, JOINTS):
        lo, hi = limits[n]
        if not (lo + LIMIT_MARGIN <= v <= hi - LIMIT_MARGIN):
            return None
    return q


def solve(x, y, z, limits):
   
    for deg in range(90, 14, -5):
        q = ik(x, y, z, math.radians(deg), limits)
        if q is not None:
            return q
    return None


def plan(colour, cx, cy, limits):
    bx, by = BUCKETS[colour]
    steps = [("open gripper", None, GRIP_OPEN),
             ("above cube", solve(cx, cy, APPROACH_Z, limits), None),
             ("down to cube", solve(cx, cy, GRASP_Z, limits), None),
             ("close gripper", None, GRIP_CLOSE),
             ("lift", solve(cx, cy, APPROACH_Z, limits), None),
             ("above %s bucket" % colour, solve(bx, by, DROP_Z, limits), None),
             ("release", None, GRIP_OPEN),
             ("park", PARK, None)]
    bad = [s[0] for s in steps if s[1] is None and s[2] is None]
    return steps, bad


def read_limits():
    limits = dict(FALLBACK_LIMITS)
    try:
        root = ET.fromstring(rospy.get_param("/robot_description"))
        for j in root.iter("joint"):
            lim = j.find("limit")
            if j.get("name") in limits and lim is not None and lim.get("lower") is not None:
                limits[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
        rospy.loginfo("joint limits read from robot_description: %s", limits)
    except Exception as e:  # noqa
        rospy.logwarn("could not read joint limits from URDF (%s); using fallback values", e)
    return limits


class Node:
    def __init__(self):
        global GRASP_Z, GRIP_OPEN, GRIP_CLOSE
        self.execute = rospy.get_param("~execute", False)
        # tunable from the launch line, e.g.  grip_close:=-0.004 grasp_z:=0.42
        GRASP_Z = rospy.get_param("~grasp_z", GRASP_Z)
        GRIP_OPEN = rospy.get_param("~grip_open", GRIP_OPEN)
        GRIP_CLOSE = rospy.get_param("~grip_close", GRIP_CLOSE)
        self.close_wait = rospy.get_param("~close_wait", 2.0)      # seconds to let the fingers squeeze
        self.close_seconds = rospy.get_param("~close_seconds", 2.0)  # fingers close slowly, they must not slam into the cube
        self.missed_below = rospy.get_param("~missed_below", -0.0085)  # fingers closed past this = nothing between them
        self.max_attempts = rospy.get_param("~max_attempts", 3)
        # "virtual": the fingers close on the cube, then the cube is carried with the tool (reliable in Gazebo)
        # "physical": only friction holds the cube (Gazebo often lets it slip)
        self.grasp_mode = rospy.get_param("~grasp_mode", "virtual")
        self.gripper_p = rospy.get_param("~gripper_p", 300.0)   # finger squeeze strength (force = p x error)
        self.gripper_d = rospy.get_param("~gripper_d", 1.1)     # damping; ~2*sqrt(p*0.001) stops the fingers vibrating
        self.carry_name, self.carry_off, self.carry_timer = None, (0.0, 0.0, 0.0), None
        self.set_state = None
        self.grip_pos = None
        self.lift_seconds = rospy.get_param("~lift_seconds", 4.5)  # slow lift so the cube is not shaken out
        rospy.loginfo("settings: grasp_z=%.3f grip_open=%.3f grip_close=%.3f close_wait=%.1f lift_seconds=%.1f",
                      GRASP_Z, GRIP_OPEN, GRIP_CLOSE, self.close_wait, self.lift_seconds)
        self.limits = read_limits()
        self.q = None
        self.colour, self.pos = "none", None
        self.pub = {n: rospy.Publisher("/%s_position/command" % n, Float64, queue_size=1) for n in JOINTS + ["gripper"]}
        if self.grasp_mode == "virtual":
            if SetModelState is None:
                rospy.logerr("gazebo_msgs is missing, falling back to physical grasp")
                self.grasp_mode = "physical"
            else:
                rospy.wait_for_service("/gazebo/set_model_state", timeout=10)
                self.set_state = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
        rospy.loginfo("grasp mode: %s", self.grasp_mode)
        self.cube_pos = {}
        if ModelStates is not None:
            rospy.Subscriber("/gazebo/model_states", ModelStates, self.on_models, queue_size=1)
        rospy.Subscriber("/joint_states", JointState, self.on_joints, queue_size=1)
        rospy.Subscriber("/detected_colour", String, lambda m: setattr(self, "colour", m.data), queue_size=1)
        rospy.Subscriber("/detected_position", PointStamped,
                         lambda m: setattr(self, "pos", (m.point.x, m.point.y)), queue_size=1)

    def set_gripper_gains(self):
        """Set the gripper controller gains from here, so no manual command is needed."""
        try:
            import dynamic_reconfigure.client
            for name in ("/gripper_position/pid", "/gripper_sub_position/pid"):
                client = dynamic_reconfigure.client.Client(name, timeout=5)
                client.update_configuration({"p": self.gripper_p, "d": self.gripper_d})
            rospy.loginfo("gripper gains set: p=%.1f d=%.2f", self.gripper_p, self.gripper_d)
        except Exception as e:  # noqa
            rospy.logwarn("could not set gripper gains (%s); the controller keeps its own values", e)

    def start_carry(self, colour):
        """Virtual grasp: from now on the cube follows the tool (keeps the offset it had when grasped)."""
        name = "cube_" + colour
        c = self.cube_pos.get(name)
        tx, ty, tz = fk(self.q)
        self.carry_off = (c[0] - tx, c[1] - ty, c[2] - tz) if c else (0.0, 0.0, 0.0)
        self.carry_name = name
        self.carry_timer = rospy.Timer(rospy.Duration(0.02), self.carry_tick)
        rospy.loginfo("virtual grasp ON: %s follows the tool (offset %+.1f %+.1f %+.1f mm)", name,
                      *[v * 1000 for v in self.carry_off])

    def carry_tick(self, _event):
        if self.carry_name is None or self.q is None:
            return
        tx, ty, tz = fk(self.q)
        st = ModelState()
        st.model_name = self.carry_name
        st.pose.position.x = tx + self.carry_off[0]
        st.pose.position.y = ty + self.carry_off[1]
        st.pose.position.z = tz + self.carry_off[2]
        st.pose.orientation.w = 1.0
        st.reference_frame = "world"
        try:
            self.set_state(st)
        except rospy.ServiceException:
            pass

    def stop_carry(self):
        if self.carry_timer is not None:
            self.carry_timer.shutdown()
            self.carry_timer = None
        if self.carry_name is not None:
            rospy.loginfo("virtual grasp OFF: %s is released", self.carry_name)
        self.carry_name = None

    def on_models(self, msg):
        for name, pose in zip(msg.name, msg.pose):
            if name.startswith("cube_"):
                self.cube_pos[name] = (pose.position.x, pose.position.y, pose.position.z)

    def report(self, tag, colour):
        """Log where the cube is relative to the tool centre (to see how the grasp really looks)."""
        if self.q is None:
            return
        tx, ty, tz = fk(self.q)
        c = self.cube_pos.get("cube_" + colour)
        if c is None:
            rospy.loginfo("[%s] tool at %.3f %.3f %.3f (cube pose not available)", tag, tx, ty, tz)
            return
        rospy.loginfo("[%s] tool %.3f %.3f %.3f | cube %.3f %.3f %.3f | cube - tool = (%+.1f, %+.1f, %+.1f) mm",
                      tag, tx, ty, tz, c[0], c[1], c[2], (c[0] - tx) * 1000, (c[1] - ty) * 1000, (c[2] - tz) * 1000)
        if tag == "lift":
            rospy.loginfo("RESULT: %s", "cube is lifted" if c[2] > 0.44 else
                          "cube stayed on the platform (it slipped out)")

    def on_joints(self, msg):
        d = dict(zip(msg.name, msg.position))
        if "gripper" in d:
            self.grip_pos = d["gripper"]
        if all(n in d for n in JOINTS):
            self.q = np.array([d[n] for n in JOINTS])

    def move(self, target, seconds=3.0, rate=25):
        while self.q is None and not rospy.is_shutdown():
            rospy.sleep(0.1)
        start, target = self.q.copy(), np.array(target)
        n = int(seconds * rate)
        r = rospy.Rate(rate)
        for i in range(1, n + 1):
            s = i / float(n)
            s = s * s * (3 - 2 * s)                       # smooth start and stop
            for k, name in enumerate(JOINTS):
                self.pub[name].publish(Float64(start[k] + s * (target[k] - start[k])))
            r.sleep()
        rospy.sleep(0.6)                                   # let the arm settle

    def grip(self, value, wait=1.5):
        self.pub["gripper"].publish(Float64(value))
        rospy.sleep(wait)

    def grip_ramp(self, target, seconds, rate=25):
        """Move the gripper to `target` gradually (a sudden jump makes the fingers hit and kick the cube)."""
        start = self.grip_pos if self.grip_pos is not None else GRIP_OPEN
        n = max(int(seconds * rate), 1)
        r = rospy.Rate(rate)
        for i in range(1, n + 1):
            self.pub["gripper"].publish(Float64(start + (target - start) * i / float(n)))
            r.sleep()

    def close_and_check(self):
        """Close slowly, hold, then check that the cube really stopped the fingers."""
        self.grip_ramp(GRIP_CLOSE, self.close_seconds)
        rospy.sleep(self.close_wait)
        pos = self.grip_pos
        rospy.loginfo("gripper after closing: %s (a 3 cm cube stops it at about -0.006)",
                      "unknown" if pos is None else "%.4f" % pos)
        if pos is not None and pos < self.missed_below:
            rospy.logwarn("fingers closed fully, so the cube is not between them")
            return False
        return True

    def wait_for_cube(self):
        """Colour must be stable for ~1.5 s before we trust it."""
        seen, last = 0, None
        while not rospy.is_shutdown():
            if self.colour in BUCKETS and self.pos is not None:
                seen = seen + 1 if self.colour == last else 1
                last = self.colour
                if seen >= 15:
                    return self.colour, self.pos
            else:
                seen, last = 0, None
            rospy.sleep(0.1)
        return None, None

    def wait_for_empty_platform(self):
        n = 0
        while not rospy.is_shutdown() and n < 15:
            n = n + 1 if self.colour == "none" else 0
            rospy.sleep(0.1)

    def run(self):
        if self.execute:
            rospy.loginfo("EXECUTE mode: the arm will move. Parking first.")
            self.set_gripper_gains()
            self.grip(GRIP_OPEN)
            self.move(PARK, 4.0)
        else:
            rospy.loginfo("DRY-RUN mode: nothing will move. Put a cube on the platform.")
        attempts = 0
        while not rospy.is_shutdown():
            colour, (cx, cy) = self.wait_for_cube()
            if colour is None:
                return
            steps, bad = plan(colour, cx, cy, self.limits)
            rospy.loginfo("detected %s cube at (%.3f, %.3f) -> %s bucket", colour, cx, cy, colour)
            for label, q, g in steps:
                if q is not None:
                    rospy.loginfo("  %-18s joints = %s   (tool at %.3f %.3f %.3f)", label,
                                  np.round(q, 2), *fk(q))
                else:
                    rospy.loginfo("  %-18s gripper = %.3f", label, g)
            if bad:
                rospy.logerr("NOT REACHABLE: %s. Move that object closer to the robot in the world file.", bad)
                if not self.execute:
                    return
                self.wait_for_empty_platform()
                continue
            if not self.execute:
                rospy.loginfo("dry-run finished. Run again with execute:=true to move the arm.")
                return
            missed = False
            for label, q, g in steps:
                rospy.loginfo("-> %s", label)
                if label == "release":
                    self.stop_carry()
                if q is not None:
                    self.move(q, self.lift_seconds if label == "lift" else 3.0)
                elif g == GRIP_CLOSE:
                    if not self.close_and_check():
                        missed = True
                        break
                    if self.grasp_mode == "virtual":
                        self.start_carry(colour)
                else:
                    self.grip(g, 1.5)
                if label in ("down to cube", "close gripper", "lift"):
                    self.report(label, colour)
            self.stop_carry()
            if missed:
                attempts += 1
                self.grip(GRIP_OPEN, 1.5)
                self.move(PARK, 4.0)
                if attempts >= self.max_attempts:
                    rospy.logerr("grasp failed %d times, stopping. Check grasp_z / cube settings.", attempts)
                    return
                rospy.logwarn("retrying (attempt %d of %d)", attempts + 1, self.max_attempts)
                continue
            attempts = 0
            rospy.loginfo("cycle done; waiting for the platform to be cleared / a new cube")
            self.wait_for_empty_platform()


if __name__ == "__main__":
    rospy.init_node("pick_and_place")
    node = Node()
    rospy.on_shutdown(node.stop_carry)
    node.run()
