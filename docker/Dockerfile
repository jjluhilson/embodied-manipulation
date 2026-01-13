FROM arm32v7/ros:noetic-ros-base

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Europe/London

# -------------------------
# Base utilities
# -------------------------
RUN apt-get update && apt-get install -y \
    locales \
    tzdata \
    python3-pip \
    && locale-gen en_US.UTF-8 \
    && ln -snf /usr/share/zoneinfo/${TZ} /etc/localtime \
    && echo ${TZ} > /etc/timezone \
    && rm -rf /var/lib/apt/lists/*

ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8

# -------------------------
# ROS workspace
# -------------------------
RUN mkdir -p /root/ros_ws/src

WORKDIR /root/ros_ws

# -------------------------
# Install example ROS package
# -------------------------
RUN apt-get update && apt-get install -y \
    python3-catkin-tools \
    ros-noetic-teleop-twist-keyboard \
    && rm -rf /var/lib/apt/lists/*
    
COPY src/ /root/ros_ws/src/
RUN /bin/bash -c "source /opt/ros/noetic/setup.bash && catkin build"

# -------------------------
# Source ROS on shell startup
# -------------------------
RUN echo "source /opt/ros/noetic/setup.bash" >> /root/.bashrc \
 && echo "source /root/ros_ws/devel/setup.bash" >> /root/.bashrc

CMD ["bash"]