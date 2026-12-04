FROM ros:humble-ros-base

# Prevent interactive prompts during apt installs
ENV DEBIAN_FRONTEND=noninteractive

# 1. Essential build tools and Python utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    usbutils \
    udev \
    python3-colcon-common-extensions \
    python3-rosdep \
    python3-pip \
    python3-argcomplete \
    python3-serial \
    python3-opencv \
    python3-numpy \
    python3-scipy \
    ros-humble-librealsense2 \
    ros-humble-realsense2-camera \
    ros-humble-realsense2-description \
    ros-humble-image-geometry \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 2. Fetch official Intel RealSense udev rules directly from source
RUN curl -sSL https://raw.githubusercontent.com/IntelRealSense/librealsense/master/config/99-realsense-libusb.rules -o /etc/udev/rules.d/99-realsense-libusb.rules

# 2. Initialize rosdep for dependency resolution
RUN rosdep update

# 3. Automatically source ROS 2 setup in interactive bash shells
# Automatically source ROS 2 and local workspace setup in interactive bash shells
RUN echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc \
 && echo "if [ -f /workspaces/CV_lab/ros2_ws/install/setup.bash ]; then source /workspaces/CV_lab/ros2_ws/install/setup.bash; fi" >> ~/.bashrc

# 4. Set working directory for your ROS workspace
WORKDIR /workspaces/CV_lab

CMD ["bash"]