# Integration evidence only; no TCP, actuator command or certified safety state.
uint8 RESERVED=1
uint8 PICKING=2
uint8 HELD=3
uint8 RELEASED=4
uint8 ROBOT_CLEAR=5
uint8 COMMITTED=6
uint8 NEEDS_RECHECK=7
uint8 RECHECKED=8
uint8 HOLD=9
uint8 NOT_READY=10
uint8 WAITING_RESERVATION=11
uint8 WAITING_CAPTURE=12
# Runtime header is status publication time; physical evidence has separate stamps.
std_msgs/Header header
string task_id
string object_instance_id
# Shape B/C/H; historical size-class records require reconciliation.
string geometry_id
# Immutable profile identifier, including its type/source/hash when available.
string geometry_profile
string input_slot_id
string reservation_token
# N / H / F / UNKNOWN. Initial selection remains UNKNOWN until observed.
string handling_label "UNKNOWN"
uint8 state
bool object_held
bool placed_pose_valid
# Externally confirmed pose, metres, with an explicit frame and observation stamp.
# Ignore the default pose unless placed_pose_valid is true.
geometry_msgs/PoseStamped placed_pose
bool released
bool robot_clear
bool recheck_required
string recheck_evidence
# Runtime context. input_slot_id is physical; station_id is a fixed station.
string station_id
string coordinator_epoch
string coordinator_boot_id
string participant_boot_id
# Current publisher boot. A replayed task retains its original participant boot.
string publisher_boot_id
uint64 index_seq
uint64 view_seq
string observation_id
string calibration_id
string phase
# SUPPLY / GRIPPER / SLOT / UNKNOWN, based on confirmed physical evidence.
string custody
bool intent_in_progress
bool occupancy_confirmed
builtin_interfaces/Time placed_at
builtin_interfaces/Time arm_clear_at
builtin_interfaces/Time occupancy_at
string capture_request_id
uint32 attempt_seq
string detail
