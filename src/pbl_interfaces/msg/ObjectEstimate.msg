# Contract 0.4: class_id=0/1/2 and geometry_id=B/C/H are shape classes.
# B1..H3 are simulation asset IDs, never these prediction classes.
uint32 detection_index
int32 class_id
string geometry_id
string tracking_id
float64 confidence
bool valid
string invalid_reason
# Coordinates are NaN when invalid. Work frame uses upward +Z.
# Verified support may be a general plane; centers stay in the named work frame.
geometry_msgs/Point center_work_m
geometry_msgs/Point center_camera_m
# RGB-D fitted dimensions above an explicitly verified support plane.
# x/y lengths lie in the support plane; z is height along its normal.
# B: x is the longer support-face side. H: x across flats, y across corners.
# C: x/y are end-face diameter. C/H side-pose geometry is not resolved.
# No size-specific STL prior is selected by class_id. The array's
# dimensions_profile_sha256 identifies the RANSAC support-plane YAML, if used.
geometry_msgs/Vector3 dimensions_m
string dimensions_source
# Direction projected into work XY, modulo shape symmetry; not a full 3D pose.
# Cylinders have no observable yaw; NaN when unobservable or invalid.
float64 yaw_rad
bool yaw_observable
float64 yaw_period_rad
float64 outline_resolution_m
# Work-Z coordinate of the fitted top at its center, not normal-axis height.
float64 top_height_m
float64[] support_widths_m
# Deprecated legacy field; always NaN for the prior-free shape fitter.
float64 observed_to_prior_area
float64 observed_to_fit_area
uint32 top_plane_points
