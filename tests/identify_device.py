"""
Utility to list and identify all sound devices (Input/Output).
Run this before and after starting a phone call to identify the 
newly created Bluetooth HFP card and its index.
"""
import pyaudio

p = pyaudio.PyAudio()

# Print with full detail this time
for i in range(p.get_device_count()):
    d = p.get_device_info_by_index(i)
    if d['maxInputChannels'] > 0 or d['maxOutputChannels'] > 0:
        print(f"{i} | IN:{d['maxInputChannels']} OUT:{d['maxOutputChannels']} | {d['name']}")
