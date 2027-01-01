"""The shared full-body camera rig for turnaround guides and Pixal3D."""
import math

FOV = math.radians(20)
DISTANCE = 3.1192049980163574
VIEWS = (
    ('front', 'view00_azim000.png', 0, 0), ('left', 'view01_azim090.png', 90, 0),
    ('back', 'view02_azim180.png', 180, 0), ('right', 'view03_azim270.png', 270, 0),
    ('frontLeft', 'view04_azim045.png', 45, 0), ('backLeft', 'view05_azim135.png', 135, 0),
    ('backRight', 'view06_azim225.png', 225, 0), ('frontRight', 'view07_azim315.png', 315, 0),
    ('frontLeftHigh', 'view08_azim045_elev020.png', 45, 20),
    ('frontRightHigh', 'view09_azim315_elev020.png', 315, 20),
)


def views_with(side_elevation=0):
    """The rig with its two side cameras raised. A level camera at the side of a T-pose sees the near hand come at it and land on the
    jaw (perspective lifts what is near above what is far); from 20 degrees above, that hand falls below the shoulder, clear of the head."""
    if not side_elevation:
        return VIEWS
    # whole degrees: the camera file names each frame by them
    raised = int(round(float(side_elevation)))
    return tuple((label, name, azimuth, raised if label in ('left', 'right') else elevation) for label, name, azimuth, elevation in VIEWS)


def camera_transform(azimuth, elevation=0):
    a, e = math.radians(azimuth), math.radians(elevation)
    sa, ca = round(math.sin(a), 10), round(math.cos(a), 10)
    se, ce = round(math.sin(e), 10), round(math.cos(e), 10)
    return [[ca, -sa * se, sa * ce, DISTANCE * sa * ce],
            [sa, ca * se, -ca * ce, -DISTANCE * ca * ce],
            [0.0, ce, se, DISTANCE * se], [0.0, 0.0, 0.0, 1.0]]
