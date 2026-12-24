"""Sizes shared by every part, in metres. Plain numbers, no Blender here.

Axes: X to the front, Y to the left side of the bus, Z up. The origin is on the ground, in the middle of the length and
width. L and R are the sides as seen by the driver: L is +Y.

The sizes come from the specification and from measure.py (rounded to 5-10 mm, left and right averaged).
The shape of the body is in shell.py, the edges of its coloured areas are in lines.json.
"""

# Wheels: 295/80 R22.5
FRONT_AXLE, REAR_AXLE = 3.53, -2.82
TYRE_RADIUS, TYRE_WIDTH = 0.522, 0.295
HUB_Z = 0.495                    # lower than the radius: the tyre is pressed flat at the ground
TYRE_OUTER_FRONT, TYRE_OUTER_REAR = 1.188, 1.243       # Y of the outer face of the front tyre and of the outer rear tyre
REAR_TWIN_GAP = 0.335            # between the middles of the two rear tyres on one side
ARCH_HALF_WIDTH = 0.60

# Heights of the lines that run along the sides
WAIST = 1.635                    # seam between the luggage doors and the panel above them
BELT = 2.37                      # lower edge of the black glass band

# Upright seams, X from the front to the rear. The waist seams go down from WAIST to the lower edge.
WHEEL_PANEL_FRONT, WHEEL_PANEL_REAR = (4.215, 2.88), (-1.96, -3.66)     # panels around the wheels, up to WAIST
WAIST_SEAMS = (*WHEEL_PANEL_FRONT, 2.225, *WHEEL_PANEL_REAR, -4.515)    # on both sides
WAIST_SEAMS_L, WAIST_SEAMS_R = (0.92, -1.12), (0.94,)                    # only on the left, only on the right
GLASS_SEAMS = (2.875, 1.225, -0.47, -2.14, -3.68)
MIDDLE_DOOR = (-0.23, -1.07)     # right side, from the lower edge to 2.335
DOOR_TOP = 2.585                 # upper edge of the front door and of the driver's window unit
FRONT_DOOR = (5.75, 4.82)        # right side
REAR_PILLAR = -5.775             # side panels and side glass end here; behind it the corner is blue from bumper to roof

# Air conditioner on the roof
AC_FRONT, AC_REAR, AC_HALF_WIDTH = 4.39, 0.0, 0.90

# Front: (X, Y, Z), Y for the left side
FRONT_EMBLEM = (6.13, 0, 0.856)
FRONT_EMBLEM_WIDTH, FRONT_EMBLEM_HEIGHT = 0.214, 0.166     # with its ring
FRONT_LETTERS = (6.11, 0.395, 1.366)                         # the outer end of the word and its middle height
FRONT_LETTERS_HEIGHT = 0.034                                 # this bus has small ones; others have about 0.050
FRONT_LAMP_LENS = (5.95, 1.080, 0.888)
FRONT_FOG_LAMP = (5.98, 1.080, 0.614)
FRONT_PLATE = (6.138, 0, 0.571)     # middle of the plate and of the pad, on the face of the pad

# Rear: (X, Y, Z), Y for the left side
REAR_PLATE = (-6.1015, 0, 1.353)     # middle of the plate, on the bottom of the hollow

# Driver's area, from interior photos through fitted cameras: 1-3 cm uncertain
CAB_FLOOR = 1.00                     # floor below the driver's seat and in front of the steps
DRIVER_Y = 0.66                      # middle of the driver's seat, the steering wheel and the gauges
STEERING_WHEEL = (5.50, DRIVER_Y, 1.725)     # middle of the rim
STEERING_RADIUS, STEERING_TILT = 0.232, 30   # outer edge of the rim; degrees between the wheel and the horizontal, the driver's side is lower
SEAT_FRONT, SEAT_TOP, SEAT_HEAD = 5.20, 1.46, 2.36     # X of the front edge of the cushion, height of its top, top of the head rest
SEAT_BASE = (4.86, 5.18)             # X of the black foot on the floor
GAUGES = (5.745, DRIVER_Y, 1.675)    # between the two round gauges, which are 0.217 apart
