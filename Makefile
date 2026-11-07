current_dir = $(shell pwd)

start_pi_if_not_started:
	@if ! docker ps -a | grep -w pi_container; then $(MAKE) _start_pi; fi

_start_pi:
	docker run \
	--detach \
	--privileged \
	--memory=600m \
	--memory-swap=1g \
	-e ROS_IP=192.168.8.244 \
	-v $(current_dir)/src/:/root/ros_ws/src/ \
	-v $(current_dir)/ruff.toml:/root/ros_ws/ruff.toml \
	--network=host \
	--name=pi_container \
	--device=/dev/bus/usb:/dev/bus/usb \
	-t \
	pi_image:latest

build_pi:
	docker buildx build -t pi_image -f ./docker/Dockerfile.pi .

kill_pi:
	-docker kill pi_container
	docker rm pi_container

start_laptop_if_not_started:
	@if ! docker ps -a | grep -w laptop_container; then $(MAKE) _start_laptop; fi

_start_laptop:
	docker run \
	--detach \
	--shm-size=2g \
	--memory=8g \
	--memory-swap=10g \
	-e DISPLAY \
	-e DISABLE_ROS1_EOL_WARNINGS= \
	-v $(current_dir)/src/:/root/ros_ws/src/ \
	-v $(current_dir)/ruff.toml:/root/ros_ws/ruff.toml \
	-v /tmp/.X11-unix:/tmp/.X11-unix \
	--network=host \
	--name=laptop_container \
	--gpus=all \
	-e MUJOCO_GL=egl \
	-e LD_LIBRARY_PATH=/usr/lib/wsl/lib \
	-v /usr/lib/wsl:/usr/lib/wsl \
	-t \
	laptop_image

build_laptop:
	docker buildx build -t laptop_image -f ./docker/Dockerfile.laptop .

kill_laptop:
	-docker kill laptop_container
	docker rm laptop_container
