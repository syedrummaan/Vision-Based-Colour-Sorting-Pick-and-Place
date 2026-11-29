#!/usr/bin/env python3

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import Image
from std_msgs.msg import String

CAM_POS = np.array([0.80, 0.0, 0.75])       # camera position in world [m] (in FRONT of the robot)
CAM_PITCH = 0.55                            # tilt down [rad]
CAM_YAW = 3.1416                            # facing back towards the robot (-x)
HFOV = 1.2                                  # horizontal field of view [rad]
IMG_W, IMG_H = 640, 480
CUBE_Z = 0.43                               # height of the cube's top face / centre region on the platform [m]
PLATFORM_XY = (0.22, 0.0)                   # pick platform position in world
ROI_HALF = 45                               # half size of the search window around the platform [px]

F_PX = (IMG_W / 2.0) / np.tan(HFOV / 2.0)   # focal length in pixels
_cy, _sy = np.cos(CAM_YAW), np.sin(CAM_YAW)
_cp, _sp = np.cos(CAM_PITCH), np.sin(CAM_PITCH)
# rotation of the camera link in the world: R = Rz(yaw) * Ry(pitch)   (SDF convention, roll = 0)
R_CAM = np.array([[_cy, -_sy, 0], [_sy, _cy, 0], [0, 0, 1]]) @ \
        np.array([[_cp, 0, _sp], [0, 1, 0], [-_sp, 0, _cp]])
# Gazebo camera: looks along link +x, image-right = link -y, image-up = link +z


def world_to_pixel(p):
    """3D world point -> pixel (u, v)."""
    q = R_CAM.T @ (np.asarray(p, dtype=float) - CAM_POS)
    return IMG_W / 2.0 - F_PX * q[1] / q[0], IMG_H / 2.0 - F_PX * q[2] / q[0]


def pixel_to_world(u, v, z=CUBE_Z):
    """Pixel (u, v) -> world (x, y) on the horizontal plane at height z."""
    ray = R_CAM @ np.array([F_PX, -(u - IMG_W / 2.0), -(v - IMG_H / 2.0)])
    t = (z - CAM_POS[2]) / ray[2]
    p = CAM_POS + t * ray
    return p[0], p[1]


# ---- HSV ranges (OpenCV: H 0-179, S 0-255, V 0-255) ----
RANGES = {
    "red":   [((0, 150, 50), (10, 255, 255)), ((170, 150, 50), (179, 255, 255))],
    "green": [((40, 150, 50), (80, 255, 255))],
    "blue":  [((100, 150, 50), (130, 255, 255))],
}
DRAW = {"red": (0, 0, 255), "green": (0, 200, 0), "blue": (255, 0, 0)}
MIN_AREA = 200  # pixels; smaller blobs are treated as noise


class ColourDetector:
    def __init__(self):
        self.bridge = CvBridge()
        self.colour_pub = rospy.Publisher("/detected_colour", String, queue_size=1)
        self.pos_pub = rospy.Publisher("/detected_position", PointStamped, queue_size=1)
        self.dbg_pub = rospy.Publisher("/colour_detector/debug_image", Image, queue_size=1)
        rospy.Subscriber("/overhead_camera/image_raw", Image, self.callback, queue_size=1)
        self.roi_cx, self.roi_cy = world_to_pixel((PLATFORM_XY[0], PLATFORM_XY[1], CUBE_Z))
        rospy.loginfo("colour_detector ready, platform search window centre at pixel (%.0f, %.0f)",
                      self.roi_cx, self.roi_cy)

    def callback(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        x0 = max(int(self.roi_cx - ROI_HALF), 0)
        x1 = min(int(self.roi_cx + ROI_HALF), IMG_W)
        y0 = max(int(self.roi_cy - ROI_HALF), 0)
        y1 = min(int(self.roi_cy + ROI_HALF), IMG_H)
        roi = img[y0:y1, x0:x1]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        best, best_area, best_centre = "none", 0, None
        for name, ranges in RANGES.items():
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            m = cv2.moments(mask, binaryImage=True)
            if m["m00"] > best_area and m["m00"] >= MIN_AREA:
                best, best_area = name, m["m00"]
                best_centre = (m["m10"] / m["m00"] + x0, m["m01"] / m["m00"] + y0)

        self.colour_pub.publish(String(data=best))
        dbg = img.copy()
        cv2.rectangle(dbg, (x0, y0), (x1, y1), (255, 255, 255), 1)
        if best_centre is not None:
            u, v = best_centre
            wx, wy = pixel_to_world(u, v)
            p = PointStamped()
            p.header = msg.header
            p.header.frame_id = "world"
            p.point.x, p.point.y, p.point.z = wx, wy, CUBE_Z
            self.pos_pub.publish(p)
            cv2.circle(dbg, (int(u), int(v)), 5, DRAW[best], -1)
            cv2.putText(dbg, "%s (%.3f, %.3f)" % (best, wx, wy), (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, DRAW[best], 2)
        else:
            cv2.putText(dbg, "none", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        self.dbg_pub.publish(self.bridge.cv2_to_imgmsg(dbg, "bgr8"))


if __name__ == "__main__":
    rospy.init_node("colour_detector")
    ColourDetector()
    rospy.spin()
