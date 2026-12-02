# Set the ROS distribution as an argument, defaulting to 'jazzy'
ARG ROS_DISTRO=jazzy

# The base image comes from the official ROS repository hosted on Docker Hub
# You can find available ROS images here: https://hub.docker.com/_/ros/tags
# We're using the ros-base image which includes core ROS 2 packages
FROM ros:${ROS_DISTRO}-ros-base

# Set the maintainer information for this Dockerfile
LABEL maintainer="AutomaticAddison<automatic_addison@todo.com>"

# Set environment variables
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV DEBIAN_FRONTEND=noninteractive

# Set the default shell to bash for RUN commands
# This ensures all RUN commands use bash instead of sh
SHELL ["/bin/bash", "-c"]

# Update the system and install essential tools
# This step upgrades all packages and installs utilities needed for development
RUN apt-get update -q && \
    apt-get upgrade -yq && \
    apt-get install -yq --no-install-recommends apt-utils wget curl git build-essential \
    vim sudo lsb-release locales bash-completion tzdata gosu gedit htop nano libserial-dev

# Install additional tools required for ROS 2 development
# These packages help with building and managing ROS 2 workspaces
RUN apt-get update -q && \
    apt-get install -y gnupg2 iputils-ping usbutils \
    python3-argcomplete python3-colcon-common-extensions python3-networkx python3-pip python3-rosdep python3-vcstool \
    python3-scipy python3-sklearn

# Install TEMPO LLM Planner Python dependencies
# - typing_extensions: Ubuntu's copy is too old for torch and pip cannot replace a
#   Debian-installed package, so install a newer copy alongside it.
# - torch from the CPU-only index: the default PyPI wheel pulls ~4-5 GB of CUDA
#   libraries that are useless without an NVIDIA GPU. Installed first so
#   sentence-transformers reuses it instead of fetching the CUDA build.
# - numpy<2: keeps Ubuntu's numpy 1.26 (ROS Python packages are built against
#   numpy 1.x, and pip cannot uninstall the Debian-installed numpy anyway).
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --ignore-installed typing_extensions && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install "numpy<2" sentence-transformers groq google-genai && \
    python3 -c "import numpy, torch, sentence_transformers, groq, google.genai; \
print('TEMPO python deps OK: numpy', numpy.__version__, 'torch', torch.__version__)"

# Set up the ROS 2 environment
# This ensures that ROS 2 commands are available in the shell
# rosdep is a tool for installing system dependencies for ROS packages
RUN rosdep update && \
    grep -F "source /opt/ros/${ROS_DISTRO}/setup.bash" /root/.bashrc || echo "source /opt/ros/${ROS_DISTRO}/setup.bash" >> /root/.bashrc && \
    grep -F "source /usr/share/colcon_argcomplete/hook/colcon-argcomplete.bash" /root/.bashrc || echo "source /usr/share/colcon_argcomplete/hook/colcon-argcomplete.bash" >> /root/.bashrc

# Install additional ROS 2 packages
RUN apt-get update && \
    apt-get install -y \
    ros-${ROS_DISTRO}-joint-state-publisher-gui \
    ros-${ROS_DISTRO}-xacro \
    ros-${ROS_DISTRO}-demo-nodes-cpp \
    ros-${ROS_DISTRO}-demo-nodes-py \
    ros-${ROS_DISTRO}-rviz2 \
    ros-${ROS_DISTRO}-moveit-ros-visualization \
    ros-${ROS_DISTRO}-rqt-reconfigure \
    ros-${ROS_DISTRO}-teleop-twist-keyboard \
    ros-${ROS_DISTRO}-rmw-cyclonedds-cpp

# Install Mesa graphics drivers
# Mesa is an open-source implementation of OpenGL and other graphics APIs
# It's crucial for 3D rendering in many applications, including RViz in ROS
RUN apt-get update && \
    apt-get install -y software-properties-common && \
    DEBIAN_FRONTEND=noninteractive add-apt-repository ppa:kisak/kisak-mesa

# Optional ROS 2 apt mirror (e.g. https://repo.huaweicloud.com/ros2/ubuntu) for
# when packages.ros.org is slow. Empty keeps packages.ros.org. Declared here,
# not at the top, so changing it does not invalidate the earlier cached layers.
# Mirrors don't carry source packages, so deb-src is dropped when one is used.
ARG ROS_APT_MIRROR=""

# Add Clearpath apt repository and install Clearpath Simulator + Nav2
RUN if [ -n "${ROS_APT_MIRROR}" ]; then \
        grep -Rl "packages.ros.org/ros2/ubuntu" /etc/apt/sources.list.d | \
        xargs -r sed -i -e "s|https\?://packages.ros.org/ros2/ubuntu|${ROS_APT_MIRROR}|g" \
                        -e "s|^Types: deb deb-src$|Types: deb|"; \
    fi && \
    wget -qO - https://packages.clearpathrobotics.com/public.key | \
    gpg --dearmor -o /usr/share/keyrings/clearpath-archive-keyring.gpg && \
    sh -c 'echo "deb [signed-by=/usr/share/keyrings/clearpath-archive-keyring.gpg] https://packages.clearpathrobotics.com/stable/ubuntu $(lsb_release -cs) main" > /etc/apt/sources.list.d/clearpath-latest.list' && \
    apt-get update && \
    apt-get install -y \
    ros-${ROS_DISTRO}-clearpath-simulator \
    ros-${ROS_DISTRO}-clearpath-robot \
    ros-${ROS_DISTRO}-clearpath-common \
    ros-${ROS_DISTRO}-clearpath-nav2-demos \
    ros-${ROS_DISTRO}-navigation2 \
    ros-${ROS_DISTRO}-nav2-bringup && \
    rm -rf /var/lib/apt/lists/*

# Create necessary directories
RUN mkdir -p /etc/udev/rules.d && \
    mkdir -p /root/warehouse_ws/src

# Copy all workspace packages into the container
COPY src /root/warehouse_ws/src

# Copy configuration files from docker directory
# Note the docker/ prefix since we're in the parent context
COPY docker/workspace.sh /root/
COPY docker/entrypoint.sh /root/
COPY docker/bash_aliases.txt /root/.bashrc_aliases
COPY docker/cyclonedds.xml /root/cyclonedds.xml

# Use CycloneDDS pinned to loopback for every ROS process (see docker/cyclonedds.xml).
# Fast DDS's shared-memory transport left stale /dev/shm locks after crashes/pkill
# (this container shares the host's /dev/shm), silently breaking node-to-node traffic.
ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ENV CYCLONEDDS_URI=file:///root/cyclonedds.xml
# Discovery stays on this machine; ROS_STATIC_PEERS must not be set for local simulation
# (Cyclone on loopback cannot reach other hosts and floods "ddsi_udp_conn_write" errors).
ENV ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

# Make scripts executable
RUN chmod +x /root/workspace.sh /root/entrypoint.sh

# Add custom bash aliases
RUN cat /root/.bashrc_aliases >> /root/.bashrc

# Run the workspace setup script
# This typically installs workspace dependencies and builds the ROS 2 packages
WORKDIR /root
RUN ./workspace.sh

# Ensure the ROS 2 workspace is sourced in every new shell
RUN echo "source /root/warehouse_ws/install/setup.bash" >> /root/.bashrc

# Set the entrypoint for the container
# This script will be run every time the container starts
ENTRYPOINT ["/root/entrypoint.sh"]

# Set the default command
# This keeps the container running indefinitely, allowing you to exec into it
CMD ["/bin/bash", "-c", "tail -f /dev/null"]
