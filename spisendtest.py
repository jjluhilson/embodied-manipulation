import spidev
import time

data = [0xAA, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F]

spi = spidev.SpiDev() # create spi object
spi.open(0, 1) # open spi port 0, device (CS) 1

spi.mode = 0

spi.max_speed_hz = 100000

#try:
#	while True:
resp = spi.xfer2(data) # transfer one byte
print("sent byte")
print("Received: ", resp)
time.sleep(0.1) # sleep for 0.1 seconds

#except KeyboardInterrupt: # Ctrl+C pressed, so…
spi.close() # … close the port before exit
