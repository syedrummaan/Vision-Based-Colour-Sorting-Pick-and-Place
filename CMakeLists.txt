cmake_minimum_required(VERSION 3.0.2)
project(rumman_project)
find_package(catkin REQUIRED COMPONENTS rospy sensor_msgs std_msgs geometry_msgs cv_bridge)
catkin_package()
catkin_install_python(PROGRAMS scripts/colour_detector.py scripts/pick_and_place.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(DIRECTORY launch worlds DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
