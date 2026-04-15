import sys
import os
import time

# Add parent directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from mislead import FillerManager

"""
Test script to verify the Mislead filler system.
Plays randomized fillers for 5 seconds and then stops.
"""

def test_mislead():
    print("\n--- Testing Mislead Filler System ---")
    # Using Device Index 8 (ensure it's active)
    manager = FillerManager(device_index=8)
    
    print("\n[Action] Starting background fillers...")
    manager.start()
    
    # Stay active for a while to hear the thinking sounds
    for i in range(10):
        print(f"  System is 'processing'... {10-i}s remaining")
        time.sleep(1)
        
    print("\n[Action] Stopping fillers (Transition to AI response)...")
    manager.stop()
    print("SUCCESS: Filler system test complete.")

if __name__ == "__main__":
    test_mislead()
