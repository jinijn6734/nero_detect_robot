cmake_minimum_required(VERSION 3.10)
project(pbl_interfaces)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(action_msgs REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ObjectEstimate.msg" "msg/ObjectEstimateArray.msg"
  "msg/HandoffRecord.msg" "msg/CellState.msg"
  "srv/ReserveInput.srv" "srv/CaptureObservation.srv"
  "action/PickToInspection.action"
  DEPENDENCIES std_msgs geometry_msgs builtin_interfaces action_msgs)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
