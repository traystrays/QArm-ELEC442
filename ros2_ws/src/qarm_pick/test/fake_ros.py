"""
Minimal stand-ins for rclpy, message types, cv_bridge and ament_index, so the ROS nodes
can be instantiated and wired together in plain pytest (no ROS install needed).
Publishing delivers synchronously to every subscriber of the same topic.
"""
import sys
import types


class Bus:
    def __init__(self):
        self.subs = {}
        self.log = []

    def deliver(self, topic, msg):
        self.log.append((topic, msg))
        for cb in list(self.subs.get(topic, [])):
            cb(msg)


BUS = Bus()


class _Msg:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class Float64MultiArray(_Msg):
    def __init__(self, data=None):
        super().__init__(data=list(data or []))


class String(_Msg):
    def __init__(self, data=''):
        super().__init__(data=data)


class Empty(_Msg):
    pass


class Header(_Msg):
    def __init__(self):
        super().__init__(stamp=0.0, frame_id='')


class _P(_Msg):
    def __init__(self, x=0.0, y=0.0, z=0.0):
        super().__init__(x=x, y=y, z=z)


Point = _P


class PointStamped(_Msg):
    def __init__(self):
        super().__init__(header=Header(), point=_P())


class Image(_Msg):
    def __init__(self, array=None, stamp=0.0):
        super().__init__(header=Header(), _array=array)
        self.header.stamp = stamp


class CameraInfo(_Msg):
    def __init__(self, k=None):
        super().__init__(k=list(k) if k is not None else [0] * 9)


class _Param:
    def __init__(self, value):
        self.value = value


class _Logger:
    def __init__(self, name):
        self.name = name
        self.lines = []

    def _log(self, level, text, **_kw):
        self.lines.append((level, text))

    def info(self, text, **kw):
        self._log('info', text, **kw)

    def warn(self, text, **kw):
        self._log('warn', text, **kw)

    warning = warn

    def error(self, text, **kw):
        self._log('error', text, **kw)


class _Pub:
    def __init__(self, topic):
        self.topic = topic

    def publish(self, msg):
        BUS.deliver(self.topic, msg)


class Node:
    overrides = {}          # node name -> {param: value}

    def __init__(self, name):
        self._name = name
        self._logger = _Logger(name)
        self.timers = []

    def declare_parameter(self, name, default=None):
        return _Param(Node.overrides.get(self._name, {}).get(name, default))

    def create_subscription(self, _type, topic, cb, _qos):
        BUS.subs.setdefault(topic, []).append(cb)

    def create_publisher(self, _type, topic, _qos):
        return _Pub(topic)

    def create_timer(self, period, cb):
        self.timers.append((period, cb))

    def get_logger(self):
        return self._logger

    def destroy_node(self):
        pass

    def destroy_subscription(self, _sub):
        pass


class CvBridge:
    def imgmsg_to_cv2(self, msg, desired_encoding=None):
        return msg._array


def install():
    """Register the fake modules in sys.modules (call before importing qarm_pick nodes)."""
    BUS.subs.clear()
    BUS.log.clear()
    mods = {
        'rclpy': types.ModuleType('rclpy'),
        'rclpy.node': types.ModuleType('rclpy.node'),
        'std_msgs': types.ModuleType('std_msgs'),
        'std_msgs.msg': types.ModuleType('std_msgs.msg'),
        'geometry_msgs': types.ModuleType('geometry_msgs'),
        'geometry_msgs.msg': types.ModuleType('geometry_msgs.msg'),
        'sensor_msgs': types.ModuleType('sensor_msgs'),
        'sensor_msgs.msg': types.ModuleType('sensor_msgs.msg'),
        'cv_bridge': types.ModuleType('cv_bridge'),
    }
    mods['rclpy'].init = lambda args=None: None
    mods['rclpy'].spin = lambda node: None
    mods['rclpy'].ok = lambda: True
    mods['rclpy'].shutdown = lambda: None
    mods['rclpy.node'].Node = Node
    mods['rclpy'].node = mods['rclpy.node']
    for n in ('Float64MultiArray', 'String', 'Empty'):
        setattr(mods['std_msgs.msg'], n, globals()[n])
    for n in ('Point', 'PointStamped'):
        setattr(mods['geometry_msgs.msg'], n, globals()[n])
    for n in ('Image', 'CameraInfo'):
        setattr(mods['sensor_msgs.msg'], n, globals()[n])
    mods['cv_bridge'].CvBridge = CvBridge
    sys.modules.update(mods)
    return BUS
