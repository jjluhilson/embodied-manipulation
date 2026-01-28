import hid
import binascii

vid=0x28bd
pid=0x0937

path = ""

for device in hid.enumerate(vid, pid):
	if device['vendor_id'] == 0x28bd and device['product_id'] == 0x0937 and device['interface_number'] == 1:
		path = device['path']

with hid.Device(path=path) as h:
	print(f'Device manufacturer: {h.manufacturer}')
	print(f'Product: {h.product}')
	print(f'Serial Number: {h.serial}')

	try:
		while True:
			data = h.read(64)
			if data:
				print(f"Received data: {binascii.hexlify(data, '-')}", end="\t")
				for i in range (0,8):
					print(f'{i}: {data[i]}', end="\t")
				print("\n")
#				print(data[1])
				if (data[1] & 0xc0 == 0xc0):
					print("not pressed")
				elif (data[1] & 0xa1 == 0xa1):
					print("touching")
				elif (data[1] & 0xa0 == 0xa0):
					print("hovering")

				if (data[1] & 0x02):
					print("bottom button pressed")
				if(data[1] & 0x04):
					print("top button pressed")

				x = (data[3] << 8) + data[2]
				y = (data[5] << 8) + data[4]
				pressure = (data[7] << 8) + data[6]
				print(f'x: {x}')
				print(f'y: {y}')
				print(f'pressure: {pressure}')

	except KeyboardInterrupt:
		print("leaving")


