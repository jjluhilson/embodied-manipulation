std_msgs/Header header

# Raw 8-byte packet, represented as hex string (e.g. "0a1b2c3d4e5f6789")
string full_buttons_packet
string full_touchpad_packet

int32 x
int32 y
int32 pressure

bool top_pressed
bool bottom_pressed
bool touching

bool[10] buttons