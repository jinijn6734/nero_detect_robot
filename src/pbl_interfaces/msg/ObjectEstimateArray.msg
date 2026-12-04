# Header stamp is the source detection stamp, frame_id is work_frame.
std_msgs/Header header
std_msgs/Header source_header
std_msgs/Header depth_header
std_msgs/Header camera_info_header
string calibration_source
string dimensions_profile_type
string dimensions_source
string dimensions_profile_sha256
# Exact TF evaluated at the source stamp, never latest-TF fallback.
bool transform_valid
geometry_msgs/TransformStamped work_from_camera
float64 camera_height_m
pbl_interfaces/ObjectEstimate[] objects
