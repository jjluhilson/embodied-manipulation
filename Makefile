start_pi_if_not_started:
	@if ! docker ps -a | grep -w pi_container; then $(MAKE) _start_pi; fi

_start_pi:
	docker run \
	--detach \
	-e ROS_IP=192.168.1.84 \
	--network=host \
	--name=pi_container \
	-t \
	pi_image:latest

build_pi:
	docker buildx build -t pi_image -f ./docker/Dockerfile.pi .


start_laptop_if_not_started:
	@if ! docker ps -a | grep -w laptop_container; then $(MAKE) _start_laptop; fi

_start_laptop:
	docker run \
	--detach \
	-e ROS_MASTER_URI=http://192.168.1.84:11311 \
	--network=host \
	--name=laptop_container \
	-t \
	laptop_image

build_laptop:
	docker buildx build -t laptop_image -f ./docker/Dockerfile.laptop .