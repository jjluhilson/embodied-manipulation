import spidev
import time

# Define SPI settings
spi_channel = 0  # SPI channel (port 0)
spi_cs = 1       # Chip Select pin (device 1)

# Create SPI object
spi = spidev.SpiDev()
spi.open(spi_channel, spi_cs)

# Set SPI mode (adjust these values based on your device requirements)
spi.max_speed_hz = 100000  # Set clock speed (e.g., 1 MHz)
spi.mode = 0b00  # Set SPI mode (CPOL=0, CPHA=0) - adjust if needed

try:
  while True:
    # Send data (one byte in this example)
    data_out = [0xAA, 0xF1, 0xD1]
    data_in = spi.xfer2(data_out)
#    print("Sent byte:", data_out[0])
#    print("Received byte:", data_in)

#    time.sleep(0.1)  # Sleep for 0.1 seconds
    if (data_in != [0]):
        print("Received byte: ", data_in)

except KeyboardInterrupt:
  # Close SPI port on exit
  spi.close()
  print("Exiting...")
