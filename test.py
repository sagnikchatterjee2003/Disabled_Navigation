import gpiod
import time
# Define the GPIO chip and line offset
CHIP_PATH = "/dev/gpiochip0" # Adjust if necessary (Jetson Orin Nano typically uses gpiochip0)
PIN_OFFSET = 8 # Physical pin 7 on Jetson Orin Nano maps to GPIO 216 (confirm for your model)
# Initialize the GPIO chip
chip = gpiod.Chip(CHIP_PATH)
try:
	# Request the GPIO line as an output
	config = gpiod.LineSettings()
	config.add_line_settings(PIN_OFFSET, gpiod.LineSettings(gpiod.LINE_REQ_DIR_OUT, output_value = 0))
	request = chip.request_lines(consumer="test_script", config=config)
	# Activate the motor
	request.set_value(PIN_OFFSET, 1)
	print(f"Activating motor on pin {PIN_OFFSET}")
	time.sleep(1)
	# Deactivate the motor
	request.set_value(PIN_OFFSET, 0)
	print(f"Deactivating motor on pin {PIN_OFFSET}")
finally:
	# Release the GPIO resources
	request.release()
	chip.close()
	print("GPIO resources released.")
