# Contract 0.4: class_id=0/1/2 and geometry_id=B/C/H are shape classes.
# B1..H3 are simulation asset IDs, never these prediction classes.
uint32 detection_index
int32 class_id
string geometry_id
string tracking_id
float64 confidence
bool valid
string invalid_reason
# Coordinates are NaN when invalid. Work surface: z=0, upward +Z.
geometry_msgs/Point center_work_m
geometry_msgs/Point center_camera_m
# RGB-D fitted dimensions above an explicitly verified support plane.
# B: x is the longer horizontal side. H: x across flats, y across corners.
# C: x/y are diameter. No size-specific STL prior is selected by class_id.
geometry_msgs/Vector3 dimensions_m
string dimensions_source
# Cylinders have no observable yaw; NaN when unobservable or invalid.
float64 yaw_rad
bool yaw_observable
float64 yaw_period_rad
float64 outline_resolution_m
float64 top_height_m
float64[] support_widths_m
# Deprecated legacy field; always NaN for the prior-free shape fitter.
float64 observed_to_prior_area
float64 observed_to_fit_area
uint32 top_plane_points
