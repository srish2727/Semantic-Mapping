FROM osrf/ros:humble-desktop

# Install packages as root
RUN apt-get update && apt-get install -y \
    ros-humble-rviz2 \
    ros-humble-gazebo-ros-pkgs \
    python3-pip \
    vim \
    sudo \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user
ARG USERNAME=rosuser
ARG USER_UID=1000
ARG USER_GID=$USER_UID

RUN groupadd --gid $USER_GID $USERNAME \
    && useradd --uid $USER_UID --gid $USER_GID -m $USERNAME \
    && echo "$USERNAME ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME

# Create runtime directory for user
RUN mkdir -p /tmp/runtime-rosuser && chown $USERNAME:$USERNAME /tmp/runtime-rosuser

# Switch to non-root user
USER $USERNAME
WORKDIR /home/$USERNAME

# Set environment variables
ENV XDG_RUNTIME_DIR=/tmp/runtime-rosuser

# Source ROS 2 in bashrc
RUN echo "source /opt/ros/humble/setup.bash" >> /home/$USERNAME/.bashrc \
    echo "source /usr/share/gazebo-11/setup.bash" >> /home/$USERNAME/.bashrc