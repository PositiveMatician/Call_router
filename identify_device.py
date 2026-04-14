# Run this before a call and after a call , you should see a new device while on a call , not the index of it , that is you input device index

import pyaudio

p = pyaudio.PyAudio()

# Print with full detail this time
for i in range(p.get_device_count()):
    d = p.get_device_info_by_index(i)
    if d['maxInputChannels'] > 0 or d['maxOutputChannels'] > 0:
        print(f"{i} | IN:{d['maxInputChannels']} OUT:{d['maxOutputChannels']} | {d['name']}")
