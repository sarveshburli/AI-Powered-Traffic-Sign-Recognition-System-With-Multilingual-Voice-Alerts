# Main.py
# Multi-language Traffic Sign Recognition GUI (English / Kannada / Hindi)
# Requirements:
#   pip install tensorflow pyqt5 pyttsx3 gTTS playsound==1.2.2 pillow

from tensorflow import keras
import numpy as np
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
import sys
import cv2
import pyttsx3
from threading import Thread, Lock
from gtts import gTTS
from playsound import playsound
import tempfile
import os
import time

# ---- Thread-safe TTS (pyttsx3 for English, gTTS+playsound for Kannada & Hindi) ----
# ---- Thread-safe TTS (pyttsx3 for English, gTTS+playsound for Kannada & Hindi) ----
tts_lock = Lock()

def speak_en(text):
    def run():
        try:
            with tts_lock:
                # create a fresh engine every time (pyttsx3 is not happy being reused across threads)
                engine = pyttsx3.init()
                engine.setProperty('rate', 150)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
        except Exception as e:
            print("pyttsx3 error:", e)
    Thread(target=run, daemon=True).start()


# gTTS based speak for kn/hi (non-blocking)
def speak_gt(text, lang_code):
    def run():
        try:
            with tts_lock:
                # create temp file
                fd, path = tempfile.mkstemp(suffix=".mp3")
                os.close(fd)
                tts = gTTS(text=text, lang=lang_code)
                tts.save(path)
                # playsound blocks, so it's run inside this thread
                playsound(path)
                try:
                    os.remove(path)
                except:
                    pass
        except Exception as e:
            print("gTTS error:", e)
    Thread(target=run, daemon=True).start()

def speak(text, lang):
    """
    lang: 'en' | 'kn' | 'hi'
    """
    if not text:
        return
    if lang == 'en':
        speak_en(text)
    elif lang == 'hi':
        # gTTS supports 'hi'
        speak_gt(text, 'hi')
    elif lang == 'kn':
        # gTTS supports Kannada as 'kn'
        speak_gt(text, 'kn')
    else:
        speak_en(text)


# ---- Load models ----
model = keras.models.load_model("traffic_classifier.h5")
detector_model = keras.models.load_model("traffic_detector.h5")

# ---- English definitions (original) ----
classes_en = {
    0: ['No traffic sign', 'Traffic sign not detected, Please upload another image'],
    1: ['Speed limit (20km/h)', 'You should stay below 20 kilometers per hour'],
    2: ['Speed limit (30km/h)', 'You should stay below 30 kilometers per hour'],
    3: ['Speed limit (50km/h)', 'You should stay below 50 kilometers per hour'],
    4: ['Speed limit (60km/h)', 'You should stay below 60 kilometers per hour'],
    5: ['Speed limit (70km/h)', 'You should stay below 70 kilometers per hour'],
    6: ['Speed limit (80km/h)', 'You should stay below 80 kilometers per hour'],
    7: ['End of speed limit (80km/h)', 'You should stay below 80 kilometers per hour'],
    8: ['Speed limit (100km/h)', 'You should stay below 100 kilometers per hour'],
    9: ['Speed limit (120km/h)', 'You should stay below 120 kilometers per hour'],
    10: ['No passing', 'You should not pass'],
    11: ['No passing veh over 3.5 tons', 'You should not pass if the vehicle is over 3.5 tons'],
    12: ['Right-of-way at intersection', 'You should stay at the right of the road'],
    13: ['Priority road', 'This is a priority road'],
    14: ['Yield', 'You should yield to the next vehicle'],
    15: ['Stop', 'You should stop the vehicle'],
    16: ['No vehicles', 'No vehicles are allowed on this road'],
    17: ['Veh > 3.5 tons prohibited', 'You should not pass if the vehicle is over 3.5 tons'],
    18: ['No entry', 'You should not enter'],
    19: ['General caution', 'General caution'],
    20: ['Dangerous curve left', 'There is a dangerous curve to the left'],
    21: ['Dangerous curve right', 'There is a dangerous curve to the right'],
    22: ['Double curve', 'There is a double curve ahead'],
    23: ['Bumpy road', 'There is a bumpy road ahead'],
    24: ['Slippery road', 'There is a slippery road ahead'],
    25: ['Road narrows on the right', 'The road is narrowing on the right'],
    26: ['Road work', 'There is road work going on ahead'],
    27: ['Traffic signals', 'There is a traffic signal ahead'],
    28: ['Pedestrians', 'This is a pedestrian area'],
    29: ['Children crossing', 'THIS IS A CHILDREN CROSSING AREA.\nWatch out for children\nReduce Speed\nObey Any Signals From a Crossing Guard'],
    30: ['Bicycles crossing', 'This is a bicycle area'],
    31: ['Beware of ice/snow', 'There might be ice or snow ahead'],
    32: ['Wild animals crossing', 'There might be wild animals ahead'],
    33: ['End speed + passing limits', 'You should stay below 80 kilometers per hour and not pass'],
    34: ['Turn right ahead', 'You should turn right ahead'],
    35: ['Turn left ahead', 'You should turn left ahead'],
    36: ['Ahead only', 'You should not turn left or right ahead'],
    37: ['Go straight or right', 'You should go straight or right and not turn left'],
    38: ['Go straight or left', 'You should go straight or left and not turn right'],
    39: ['Keep right', 'You should keep right and not turn left'],
    40: ['Keep left', 'You should keep left and not turn right'],
    41: ['Roundabout mandatory', 'You should go around the roundabout'],
    42: ['End of no passing', 'You should not pass'],
    43: ['End no passing vehicle with a weight greater than 3.5 tons', 'You should not pass if the vehicle is over 3.5 tons']
}

# ---- Kannada translations (kn) ----
# Short, clear translations for UI and speech
classes_kn = {
    0: ['ಟ್ರಾಫಿಕ್ ಸೂಚಕ ಇಲ್ಲ','ಟ್ರಾಫಿಕ್ ಸೂಚಕ ಕಂಡುಬರುವುದಿಲ್ಲ. ದಯವಿಟ್ಟು ಮತ್ತೊಂದು ಚಿತ್ರ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ'],
    1: ['ವೇಗ ಮಿತಿ (20 km/h)','ನೀವು 20 ಕಿಲೋಮೀಟರ್‌ಗಳಿಗಿಂತ ಕಡಿಮೆಯಾದ ವೇಗದಲ್ಲಿ ಸಾಗಬೇಕು'],
    2: ['ವೇಗ ಮಿತಿ (30 km/h)','ನೀವು 30 ಕಿಲೋಮೀಟರ್‌ಗಳಿಗಿಂತ ಕಡಿಮೆಯಾದ ವೇಗದಲ್ಲಿ ಸಾಗಬೇಕು'],
    3: ['ವೇಗ ಮಿತಿ (50 km/h)','ನೀವು 50 ಕಿಲೋಮೀಟರ್‌ಗಳಿಗಿಂತ ಕಡಿಮೆಯಾದ ವೇಗದಲ್ಲಿ ಸಾಗಬೇಕು'],
    4: ['ವೇಗ ಮಿತಿ (60 km/h)','ನೀವು 60 ಕಿಲೋಮೀಟರ್‌ಗಳಿಗಿಂತ ಕಡಿಮೆಯಾದ ವೇಗದಲ್ಲಿ ಸಾಗಬೇಕು'],
    5: ['ವೇಗ ಮಿತಿ (70 km/h)','ನೀವು 70 ಕಿಲೋಮೀಟರ್‌ಗಳಿಗಿಂತ ಕಡಿಮೆಯಾದ ವೇಗದಲ್ಲಿ ಸಾಗಬೇಕು'],
    6: ['ವೇಗ ಮಿತಿ (80 km/h)','ನೀವು 80 ಕಿಲೋಮೀಟರ್‌ಗಳಿಗಿಂತ ಕಡಿಮೆಯಾದ ವೇಗದಲ್ಲಿ ಸಾಗಬೇಕು'],
    7: ['ವೇಗ ಮಿತಿ ಕೊನೆ (80 km/h)','80 km/h ವೇಗ ಮಿತಿ ಅಂತ್ಯ'],
    8: ['ವೇಗ ಮಿತಿ (100 km/h)','ನೀವು 100 ಕಿಲೋಮೀಟರ್‌ಗಳಿಗಿಂತ ಕಡಿಮೆಯಾದ ವೇಗದಲ್ಲಿ ಸಾಗಬೇಕು'],
    9: ['ವೇಗ ಮಿತಿ (120 km/h)','ನೀವು 120 ಕಿಲೋಮೀಟರ್‌ಗಳಿಗಿಂತ ಕಡಿಮೆಯಾದ ವೇಗದಲ್ಲಿ ಸಾಗಬೇಕು'],
    10: ['ಹೆಚ್ಛಿನಗಾರಿಕೆ ನಿರ್ಬಂಧ','ನೀವು ಮುಂದಕ್ಕೆ ಹೋಗಬಾರದು / ಮುಂದೆ ಹಂಚಬಾರದು'],
    11: ['3.5 ಟನ್ ಮೀರಿದ ವಾಹನಗಳಿಗೆ ಹಂಚಬೇಡಿ','3.5 ಟನ್ ಗಿಂತ ಹೆಚ್ಚಾದ ವಾಹನಗಳ ಮೇಲೆ ಹಂಚಬಾರದು'],
    12: ['ಚೊಕ್ಕಟೆಯಲ್ಲಿ ಹಕ್ಕು-ಮಾರ್ಗ','ನೀವು ರಸ್ತೆಯ ಬಲ ಭಾಗದಲ್ಲಿ ಇರಬೇಕು'],
    13: ['ಪ್ರಯಾರಿಟಿ ರಸ್ತೆ','ಇದು ಆದ್ಯತೆ ಹೊಂದಿರುವ ರಸ್ತೆ'],
    14: ['ರೊಕ್ಕು ಕೊಡಿ','ನೀವು ಮುಂದಿನ ವಾಹನಕ್ಕೆ ರೊಕ್ಕು ಕೊಡಿ'],
    15: ['ನಿಲ್ಲಿಸಿ','ನೀವು ವಾಹನವನ್ನು ನಿಲ್ಲಿಸಬೇಕು'],
    16: ['ವಾಹನಗಳಿಗೆ ಅನುಮತಿ ಇಲ್ಲ','ಈ ರಸ್ತೆಯಲ್ಲಿ ಯಾವುದೇ ವಾಹನಗಳಿಗೆ ಅನುಮತಿ নেই'],
    17: ['3.5 ಟನ್ ಮೀರಿದ ವಾಹನ ನಿರ್ಬಂಧ','3.5 ಟನ್ ಗಿಂತ ಹೆಚ್ಚಾದ ವಾಹನಗಳಿಗೆ ಹಂಚಬೇಡಿ'],
    18: ['ಪ್ರವೇಶ ನಿರ್ಬಂಧ','ನೀವು ಪ್ರವೇಶಿಸಬಾರದು'],
    19: ['ಸಾಮಾನ್ಯ ಎಚ್ಚರಿಕೆ','ಸಾಮಾನ್ಯ ಎಚ್ಚರಿಕೆ'],
    20: ['ಎಡಕ್ಕೆ ಅಪಾಯಕಾರಿ ತಿರುವು','ಎಡಕ್ಕೆ ಅಪಾಯಕಾರಿ ತಿರುವು ಇದೆ'],
    21: ['ಬಲಕ್ಕೆ ಅಪಾಯಕಾರಿ ತಿರುವು','ಬಲಕ್ಕೆ ಅಪಾಯಕಾರಿ ತಿರುವು ಇದೆ'],
    22: ['ಎರಡು ತಿರುವುಗಳು','ಮುಂದೆ ಎರಡು ತಿರುವುಗಳ ಸರಣಿ ಇದೆ'],
    23: ['ರಸ್ತೆಯಲ್ಲಿ ಕಾಡು','ಮುಂದೆ ರಸ್ತೆ ಅಸಭ್ಯವಾಗಿದೆ / ಅಡಚಣೆ ಇದೆ'],
    24: ['ಆರ್ತಿಕ ಸ್ಲಿಪರ್','ಮುಂದೆ ನಗರಿ ಅಥವಾ ಸ್ಲಿಪ್ಪರಿ ರಸ್ತೆ ಇದೆ'],
    25: ['ದಾರಿಯು ಬಲಕ್ಕೆ ಸಂಕೀರ್ಣವಾಗುತ್ತದೆ','ರಸ್ತೆ ಬಲಕ್ಕೆ ಸಂಕೀರ್ಣವಾಗುತ್ತಿದೆ'],
    26: ['ರಸ್ತೆ ಕೆಲಸ','ಮುಂದೆ ರಸ್ತಾ ಕೆಲಸ ನಡೆದುಕೊಳ್ಳುತ್ತಿದೆ'],
    27: ['ಟ್ರಾಫಿಕ್ ಸಿಗ್ನಲ್','ಮುಂದೆ ಟ್ರಾಫಿಕ್ ಸಿಗ್ನಲ್ ಇದೆ'],
    28: ['ಠಾಣಿಗೆ ಜನರು','ಇದು ಪಾದಚಾರಿ ಪ್ರದೇಶ'],
    29: ['ಮಕ್ಕಳ ಕ್ರಾಸ್‌ಿಂಗ್','ಮಕ್ಕಳಿಗೆ ಕ್ರಾಸ್ ಮಾಡಲು ಜಾಗ.\nಮಕ್ಕಳನ್ನು ಗಮನಿಸಿ\nವೇಗವನ್ನು ಕಡಿಮೆ ಮಾಡಿ'],
    30: [' سائيಕಲ್ ಕ್ರಾಸ್‌ನ್','ಇದು سائيಕಲ್ ಬಳಕೆಯ ಪ್ರದೇಶ'],
    31: ['ಹಿಮ/ಐಸ್ ಎಚ್ಚರಿಕೆ','ಮುಂದೆ ಹಿಮ ಅಥವಾ ಐಸ್ ಇರಬಹುದು'],
    32: ['ಕಾಡುಪ್ರಾಣಿ ಕ್ರಾಸ್','ಮುಂದೆ ಕಾಡು ಪ್ರಾಣಿಗಳು ಬರುತ್ತಿರಬಹುದು'],
    33: ['ವೇಗ + ಹಂಚುವ ತಡೆ ಅಂತ್ಯ','80 km/h ಒಳಗೆ ಇರಿ ಮತ್ತು ಹಂಚಬೇಡಿ'],
    34: ['ಮುಂದೆ ಬಲಕ್ಕೆ ಮರುಳಿರಿ','ನೀವು ಮುಂದೇ ಬಲಕ್ಕೆ ತಿರುಗಬೇಕು'],
    35: ['ಮುಂದೆ ಎಡಕ್ಕೆ ಮರುಳಿರಿ','ನೀವು ಮುಂದೇ ಎಡಕ್ಕೆ ತಿರುಗಬೇಕು'],
    36: ['ಮುಂದೇ ಮಾತ್ರ','ಇಲ್ಲಿ ಎಡ ಅಥವಾ ಬಲಕ್ಕೆ ತಿರುಗಬಾರದು'],
    37: ['ಮುಂದೆ ಹೋಗಿ ಅಥವಾ ಬಲಕ್ಕೆ ಹೋಗಿ','ಮುಂದೆ ಹೋಗಿ ಅಥವಾ ಬಲಕ್ಕೆ ಹೋಗಿ; ಎಡಕ್ಕೆ ತಿರುಗಬೇಡಿ'],
    38: ['ಮುಂದೆ ಹೋಗಿ ಅಥವಾ ಎಡಕ್ಕೆ','ಮುಂದೆ ಹೋಗಿ ಅಥವಾ ಎಡಕ್ಕೆ ಹೋಗಿ; ಬಲಕ್ಕೆ ತಿರುಗಬೇಡಿ'],
    39: ['ಬಲತ್ತಿರಬೇಕು','ನೀವು ಬಲಭಾಗದಲ್ಲಿರಬೇಕು'],
    40: ['ಎಡತ್ತಿರಬೇಕು','ನೀವು ಎಡಭಾಗದಲ್ಲಿರಬೇಕು'],
    41: ['ರೌಂಡಬೌಟ್ (ಬಾಧ್ಯ)','ರೌಂಡಬೌಟ್ ಅನ್ನು ಸುತ್ತಿರಿ'],
    42: ['ಹಂಚುವ ತಡೆ ಕೊನೆ','ನೀವು ಹಂಚಬೇಡಿ'],
    43: ['3.5 ಟನ್ ಗಿಂತ ದೊಡ್ಡ ವಾಹನ ಹಂಚುವ ತಡೆ ಕೊನೆ','3.5 ಟನ್ ಗಿಂತ ದೊಡ್ಡ ವಾಹನಕ್ಕಾಗಿ ಹಂಚುವ ನಿರ್ಬಂಧ ಅಂತ್ಯ']
}

# ---- Hindi translations (hi) ----
classes_hi = {
    0: ['कोई ट्रैफ़िक साइन नहीं','ट्रैफ़िक साइन नहीं मिला। कृपया किसी अन्य छवि को अपलोड करें'],
    1: ['गति सीमा (20 km/h)','आप 20 किलोमीटर प्रति घंटा से नीचे रहना चाहिए'],
    2: ['गति सीमा (30 km/h)','आप 30 किलोमीटर प्रति घंटा से नीचे रहना चाहिए'],
    3: ['गति सीमा (50 km/h)','आप 50 किलोमीटर प्रति घंटा से नीचे रहना चाहिए'],
    4: ['गति सीमा (60 km/h)','आप 60 किलोमीटर प्रति घंटा से नीचे रहना चाहिए'],
    5: ['गति सीमा (70 km/h)','आप 70 किलोमीटर प्रति घंटा से नीचे रहना चाहिए'],
    6: ['गति सीमा (80 km/h)','आप 80 किलोमीटर प्रति घंटा से नीचे रहना चाहिए'],
    7: ['गति सीमा समाप्त (80 km/h)','80 km/h गति सीमा समाप्त'],
    8: ['गति सीमा (100 km/h)','आप 100 किलोमीटर प्रति घंटा से नीचे रहना चाहिए'],
    9: ['गति सीमा (120 km/h)','आप 120 किलोमीटर प्रति घंटा से नीचे रहना चाहिए'],
    10: ['पासिंग निषेध','आपको पारित नहीं करना चाहिए'],
    11: ['3.5 टन से अधिक वाहनों के लिए पासिंग निषेध','यदि वाहन 3.5 टन से अधिक है तो पारित न करें'],
    12: ['चौराहा: प्राथमिकता मार्ग','आपको सड़क के दाईं ओर रहना चाहिए'],
    13: ['प्राधिकार वाली सड़क','यह एक प्राथमिकता सड़क है'],
    14: ['रोकें','आपको अगले वाहन को प्राथमिकता देनी चाहिए'],
    15: ['रुको','आपको वाहन रोकना चाहिए'],
    16: ['वाहन निषेध','इस सड़क पर कोई वाहन अनुमति नहीं है'],
    17: ['3.5 टन से भारी वाहन निषेध','3.5 टन से अधिक वाहन होने पर पारित न करें'],
    18: ['प्रवेश निषेध','आप प्रवेश नहीं कर सकते'],
    19: ['सामान्य सावधानी','सामान्य सावधानी बरतें'],
    20: ['खतरनाक मोड़ बायाँ','बाएँ दिशा में खतरनाक मोड़ है'],
    21: ['खतरनाक मोड़ दायाँ','दाहिनी दिशा में खतरनाक मोड़ है'],
    22: ['डबल मोड़','आगे डबल मोड़ है'],
    23: ['उबड़-खाबड़ रास्ता','आगे सड़क उबड़-खाबड़ है'],
    24: ['फिसलन भरी सड़क','आगे फिसलन हो सकती है'],
    25: ['सड़क दाईं ओर संकुचित','सड़क दाईं ओर संकुचित हो रही है'],
    26: ['सड़क निर्माण','आगे सड़क निर्माण चल रहा है'],
    27: ['ट्रैफ़िक सिग्नल','आगे ट्रैफ़िक सिग्नल है'],
    28: ['पैदल यात्री','यह पैदल मार्ग क्षेत्र है'],
    29: ['बच्चे पार कर रहे हैं','यह बच्चों का क्रॉसिंग क्षेत्र है।\nबच्चों का ध्यान रखें\nगति कम करें'],
    30: ['साइकिल पार कर रहे हैं','यह साइकिल क्षेत्र है'],
    31: ['बर्फ/बर्फीला सतह','आगे बर्फ या बर्फीला सतह हो सकती है'],
    32: ['वन्यजीव क्रॉसिंग','आगे जंगली जानवर आ सकते हैं'],
    33: ['गति व पासिंग सीमा समाप्त','आप 80 km/h से नीचे रहकर पारित न करें'],
    34: ['आगे दाहिने मुड़ें','आपको आगे दाहिने मुड़ना चाहिए'],
    35: ['आगे बाएँ मुड़ें','आपको आगे बाएँ मुड़ना चाहिए'],
    36: ['सिर्फ सीधे आगे','यहाँ बाएँ या दाएँ मुड़ें नहीं'],
    37: ['सीधे या दाएँ जाएँ','सीधे या दाएँ जाएँ; बाएँ न मोड़ें'],
    38: ['सीधे या बाएँ जाएँ','सीधे या बाएँ जाएँ; दाएँ न मोड़ें'],
    39: ['दाएँ रहें','आपको दाएँ रहना चाहिए'],
    40: ['बाएँ रहें','आपको बाएँ रहना चाहिए'],
    41: ['राउंडअबाउट अनिवार्य','आप राउंडअबाउट के चारों ओर जाएँ'],
    42: ['पासिंग समाप्त','आपको पारित नहीं करना चाहिए'],
    43: ['3.5 टन से भारी वाहन पासिंग समाप्त','3.5 टन से अधिक वाहनों के लिए पासिंग निषेध समाप्त']
}

# Combine translations into single structure for easy lookup
translations = {
    'en': classes_en,
    'kn': classes_kn,
    'hi': classes_hi
}

# ---- UI Window ----
class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.current_lang = 'en'  # default
        self.setWindowTitle('Traffic Sign Recognition')
        self.setGeometry(200, 200, 1200, 800)
        self.setFixedSize(self.size())
        self.UI()

    def UI(self):
        # Background label
        self.bg_label = QLabel(self)
        # If gui.jpg path differs, update below
        bg_path = "C:\\Users\\HP\\Desktop\\FYP FINAL\\gui.jpg"
        if os.path.exists(bg_path):
            bg_image = QPixmap(bg_path).scaled(1200, 800)
            self.bg_label.setPixmap(bg_image)
        self.bg_label.setFixedSize(1200, 800)
        self.bg_label.show()

        # Language selector
        self.lang_combo = QComboBox(self)
        self.lang_combo.setGeometry(20, 20, 140, 32)
        self.lang_combo.addItem("English", 'en')
        self.lang_combo.addItem("Kannada", 'kn')
        self.lang_combo.addItem("Hindi", 'hi')
        self.lang_combo.currentIndexChanged.connect(self.change_language)
        self.lang_combo.show()

        # ---------- NEW: Speed input + button (top-right) ----------
        self.speed_label = QLabel(self.translate_ui('Speed (km/h):'), self)
        self.speed_label.setGeometry(900, 20, 120, 30)

        self.speed_input = QLineEdit(self)
        self.speed_input.setGeometry(1025, 20, 60, 30)
        self.speed_input.setValidator(QIntValidator(0, 300, self))  # allow 0–300

        self.speed_button = QPushButton(self.translate_ui('CHECK SPEED'), self)
        self.speed_button.setGeometry(900, 60, 185, 32)
        self.speed_button.clicked.connect(self.check_speed)
        # -----------------------------------------------------------

        # Buttons container
        self.buttons_widget = QWidget(self)
        self.buttons_widget.setGeometry(150, 550, 900, 80)
        layout = QHBoxLayout()
        layout.setSpacing(50)

        # Add Image Button
        self.add_image_button = QPushButton(self.translate_ui('ADD IMAGE'))
        self.add_image_button.setToolTip(self.translate_ui('Add image'))
        self.add_image_button.setStyleSheet("""
            QPushButton {
                background-color: #f1c40f;
                border-radius: 15px;
                font-weight: bold;
                font-size: 16px;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #f39c12;
            }
        """)
        self.add_image_button.clicked.connect(self.add_image)
        layout.addWidget(self.add_image_button)

        # Classify Button
        self.classify_button = QPushButton(self.translate_ui('CLASSIFY'))
        self.classify_button.setToolTip(self.translate_ui('Classify'))
        self.classify_button.setEnabled(False)
        self.classify_button.setStyleSheet("""
            QPushButton {
                background-color: #2ecc71;
                border-radius: 15px;
                font-weight: bold;
                font-size: 16px;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #27ae60;
            }
        """)
        self.classify_button.clicked.connect(lambda: self.predict(self.image_path))
        layout.addWidget(self.classify_button)

        # Camera Button
        self.camera_button = QPushButton(self.translate_ui('CAMERA'))
        self.camera_button.setToolTip(self.translate_ui('Use camera'))
        self.camera_button.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                border-radius: 15px;
                font-weight: bold;
                font-size: 16px;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
        """)
        self.camera_button.clicked.connect(self.use_camera)
        layout.addWidget(self.camera_button)

        self.buttons_widget.setLayout(layout)

        # Image display
        self.image = QLabel(self)
        self.image.setGeometry(450, 50, 300, 300)
        self.image.setStyleSheet("border: 2px solid #2c3e50; border-radius: 10px; background-color: #ecf0f1;")
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setText(self.translate_ui("No Image"))
        self.image.show()

        # Probability Label
        self.prob_label = QLabel(self)
        self.prob_label.setGeometry(450, 380, 300, 50)
        self.prob_label.setStyleSheet("""
            QLabel {
                color: #2980b9;
                font-weight: bold;
                font-size: 14px;
                border: 1px solid #bdc3c7;
                border-radius: 5px;
                background-color: #ecf0f1;
            }
        """)
        self.prob_label.setAlignment(Qt.AlignCenter)
        self.prob_label.setText(self.translate_ui("No Image selected"))
        self.prob_label.show()

        # Class label
        self.label = QLabel(self)
        self.label.setGeometry(300, 440, 600, 40)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setStyleSheet("""
            QLabel {
                color: #34495e;
                font-weight: bold;
                font-size: 18px;
            }
        """)
        self.label.setText(self.translate_ui("No Image selected"))
        self.label.show()

        # Description box
        self.description_box = QTextEdit(self)
        self.description_box.setGeometry(250, 500, 700, 40)
        self.description_box.setEnabled(False)
        self.description_box.setStyleSheet("""
            QTextEdit {
                color: #c0392b;
                font-size: 14px;
                border: 1px solid #bdc3c7;
                border-radius: 5px;
                background-color: #ecf0f1;
            }
        """)
        self.description_box.setAlignment(Qt.AlignCenter)
        self.show()

        # Welcome message (single language at open)
        welcome = {
            'en': (
                'Traffic signs provide valuable information to drivers and other road users. '
                'They represent rules that are in place to keep you safe, and help to communicate messages to drivers and pedestrians '
                'that can maintain order and reduce accidents. Neglecting them can be dangerous.'
            ),
            'kn': (
                'ಟ್ರಾಫಿಕ್ ಸೂಚನೆಗಳು ಚಾಲಕರಿಗೆ ಮತ್ತು ರಸ್ತೆಯ ಬಳಕೆದಾರರಿಗೆ ಮೌಲ್ಯಯುತ ಮಾಹಿತಿಯನ್ನು ಒದಗಿಸುತ್ತವೆ. '
                'ಇವು ಭದ್ರತೆಯನ್ನು ಹೊಂದಿಸಲು ನಿಯಮಗಳನ್ನು ಪ್ರತಿಬಿಂಬಿಸುತ್ತವೆ ಮತ್ತು ಅಪಘಾತ ಕಡಿಮೆ ಮಾಡಲು ಸಹಾಯ ಮಾಡುತ್ತವೆ.'
            ),
            'hi': (
                'ट्रैफ़िक संकेत चालकों और अन्य सड़क उपयोगकर्ताओं के लिए महत्वपूर्ण जानकारी प्रदान करते हैं। '
                'ये आपकी सुरक्षा के लिए नियम बताते हैं और दुर्घटनाएँ कम करने में मदद करते हैं।'
            )
        }
        self.welcome_window = QMessageBox()
        self.welcome_window.setWindowTitle(self.translate_ui('Welcome'))
        self.welcome_window.setText(welcome.get(self.current_lang, welcome['en']))
        self.welcome_window.setStyleSheet('QLabel {color: red; font-weight: bold; font-size: 14px;}')
        self.welcome_window.show()

    def translate_ui(self, text):
        """
        Simple mapping for a few UI strings. For unknown strings, just return text.
        """
        ui_map = {
            'ADD IMAGE': {'en': 'ADD IMAGE', 'kn': 'ಚಿತ್ರ ಸೇರಿಸಿ', 'hi': 'छवि जोड़ें'},
            'Add image': {'en': 'Add image', 'kn': 'ಚಿತ್ರ ಸೇರಿಸಿ', 'hi': 'छवि जोड़ें'},
            'CLASSIFY': {'en': 'CLASSIFY', 'kn': 'ವರ್ಗೀಕರಿಸಿ', 'hi': 'वर्गीकृत करें'},
            'Classify': {'en': 'Classify', 'kn': 'ವರ್ಗೀಕರಿಸಿ', 'hi': 'वर्गीकृत करें'},
            'CAMERA': {'en': 'CAMERA', 'kn': 'ಕ್ಯಾಮೆರಾ', 'hi': 'कैमरा'},
            'Use camera': {'en': 'Use camera', 'kn': 'ಕ್ಯಾಮೆರಾವನ್ನು ಉಪಯೋಗಿಸಿ', 'hi': 'कैमरा उपयोग करें'},
            'No Image': {'en': 'No Image', 'kn': 'ಯಾವುದೇ ಚಿತ್ರ ಇಲ್ಲ', 'hi': 'कोई छवि नहीं'},
            'No Image selected': {'en': 'No Image selected', 'kn': 'ಯಾವುದೇ ಚಿತ್ರ ಆಯ್ಕೆಯಾಗಿಲ್ಲ', 'hi': 'कोई छवि चयनित नहीं'},
            'Welcome': {'en': 'Welcome', 'kn': 'ಸ್ವಾಗತ', 'hi': 'स्वागत'},
            'Open File': {'en': 'Open File', 'kn': 'ಫೈಲ್ ತೆರೆಯಿರಿ', 'hi': 'फ़ाइल खोलें'},
            'Error': {'en': 'Error', 'kn': 'ದೋಷ', 'hi': 'त्रुटि'},
            'Camera': {'en': 'Camera', 'kn': 'ಕ್ಯಾಮೆರಾ', 'hi': 'कैमरा'},
            "Press 'SPACE' to capture": {
                'en': "Press 'SPACE' to capture and 'ESC' to exit.",
                'kn': "ಕ್ಯಾಪ್ಚರ್ ಮಾಡಲು 'SPACE' ಒತ್ತಿ ಮತ್ತು ನಿರ್ಗಮಿಸಲು 'ESC' ಒತ್ತಿ.",
                'hi': "'SPACE' दबाकर कैप्चर करें और बाहर निकलने के लिए 'ESC' दबाएँ।"
            },
            # NEW UI STRINGS FOR SPEED FEATURE
            'Speed (km/h):': {
                'en': 'Speed (km/h):',
                'kn': 'ವೇಗ (km/h):',
                'hi': 'गति (km/h):'
            },
            'CHECK SPEED': {
                'en': 'CHECK SPEED',
                'kn': 'ವೇಗ ಪರಿಶೀಲಿಸಿ',
                'hi': 'गति जाँचें'
            }
        }
        entry = ui_map.get(text)
        if entry:
            return entry.get(self.current_lang, entry['en'])
        return text

    def change_language(self, idx):
        self.current_lang = self.lang_combo.itemData(idx)
        # Update texts in UI to selected language
        self.add_image_button.setText(self.translate_ui('ADD IMAGE'))
        self.add_image_button.setToolTip(self.translate_ui('Add image'))
        self.classify_button.setText(self.translate_ui('CLASSIFY'))
        self.classify_button.setToolTip(self.translate_ui('Classify'))
        self.camera_button.setText(self.translate_ui('CAMERA'))
        self.camera_button.setToolTip(self.translate_ui('Use camera'))
        self.image.setText(self.translate_ui('No Image'))
        self.prob_label.setText(self.translate_ui('No Image selected'))
        self.label.setText(self.translate_ui('No Image selected'))

        # Update speed widgets text
        self.speed_label.setText(self.translate_ui('Speed (km/h):'))
        self.speed_button.setText(self.translate_ui('CHECK SPEED'))

        # update welcome text if open
        try:
            if self.welcome_window:
                # simply close and reopen localized welcome
                self.welcome_window.close()
                self.welcome_window = QMessageBox()
                self.welcome_window.setWindowTitle(self.translate_ui('Welcome'))
                welcome_texts = {
                    'en': (
                        'Traffic signs provide valuable information to drivers and other road users. '
                        'They represent rules that are in place to keep you safe, and help to communicate messages to drivers and pedestrians '
                        'that can maintain order and reduce accidents. Neglecting them can be dangerous.'
                    ),
                    'kn': (
                        'ಟ್ರಾಫಿಕ್ ಸೂಚನೆಗಳು ಚಾಲಕರಿಗೆ ಮತ್ತು ರಸ್ತೆ ಬಳಕೆದಾರರಿಗೆ ಮೌಲ್ಯಯುತ ಮಾಹಿತಿಯನ್ನು ಒದಗಿಸುತ್ತವೆ. '
                        'ಇವು ಭದ್ರತೆಯನ್ನು ಹೊಂದಿಸಲು ನಿಯಮಗಳನ್ನು ಪ್ರತಿಬಿಂಬಿಸುತ್ತವೆ ಮತ್ತು ಅಪಘಾತ ಕಡಿಮೆ ಮಾಡಲು ಸಹಾಯ ಮಾಡುತ್ತವೆ.'
                    ),
                    'hi': (
                        'ट्रैफ़िक संकेत चालकों और अन्य सड़क उपयोगकर्ताओं के लिए महत्वपूर्ण जानकारी प्रदान करते हैं। '
                        'ये आपकी सुरक्षा के लिए नियम बताते हैं और दुर्घटनाएँ कम करने में मदद करते हैं।'
                    )
                }
                self.welcome_window.setText(welcome_texts.get(self.current_lang, welcome_texts['en']))
                self.welcome_window.setStyleSheet('QLabel {color: red; font-weight: bold; font-size: 14px;}')
                self.welcome_window.show()
        except Exception:
            pass

    def add_image(self):
        self.image_path = QFileDialog.getOpenFileName(self, self.translate_ui('Open File'))[0]
        if not self.image_path:
            return
        self.image.setPixmap(QPixmap(self.image_path).scaled(300, 300, Qt.KeepAspectRatio))
        self.classify_button.setEnabled(True)
        self.image.show()

    def _predict(self, image, model_local):
        x = model_local.predict(image)
        pred = int(np.argmax(x))
        y = float(x[0][pred])
        prob = y * 100
        return pred, prob

    def predict(self, image_path):
        try:
            image = keras.preprocessing.image.load_img(image_path, target_size=(30, 30))
            image = keras.preprocessing.image.img_to_array(image)
            image = image.reshape(1, 30, 30, 3)

            pred_det, prob_det = self._predict(image, detector_model)
            # detector_model: label 1 -> traffic sign, 0 -> no sign
            if pred_det == 1:
                pred_cls, prob_cls = self._predict(image, model)
                # classifier predicts 0..42 corresponding to sign classes 1..43 in your classes dict
                lookup_index = pred_cls + 1
                class_entry = translations[self.current_lang].get(lookup_index, None)
                # fallback to english if not found
                if class_entry is None:
                    class_entry = translations['en'].get(lookup_index, classes_en.get(0))
                prob_display = int(prob_cls)
            else:
                class_entry = translations[self.current_lang].get(0, translations['en'][0])
                prob_display = int(prob_det)

            # class_entry is [title, description]
            title = class_entry[0]
            desc = class_entry[1]
            # Update UI
            self.label.setText(title)
            if self.current_lang == 'en':
                self.prob_label.setText(f"Probability of accurate prediction: {prob_display}%")
            elif self.current_lang == 'kn':
                self.prob_label.setText(f"ನಿಖರವಾದ ನಿರ್ಣಯದ ಸಾಧ್ಯತೆ: {prob_display}%")
            elif self.current_lang == 'hi':
                self.prob_label.setText(f"सटीक भविष्यवाणी की संभावना: {prob_display}%")
            self.description_box.setText(desc)

            # Speak: combine title and description briefly
            speak_text = title + ". " + (desc if len(desc) < 200 else desc[:200])
            # gTTS uses 'hi' and 'kn' codes; english uses pyttsx3
            lang_code_for_tts = self.current_lang
            speak(speak_text, lang_code_for_tts)

        except Exception as e:
            QMessageBox.warning(self, self.translate_ui('Error'), str(e))
            print("Prediction error:", e)

    # ---------- NEW: Speed check logic ----------
    def check_speed(self):
        text = self.speed_input.text().strip()
        if not text:
            # Simple per-language message
            messages = {
                'en': "Please enter speed value.",
                'kn': "ದಯವಿಟ್ಟು ವೇಗದ ಮೌಲ್ಯವನ್ನು ನಮೂದಿಸಿ.",
                'hi': "कृपया गति का मान दर्ज करें।"
            }
            QMessageBox.warning(self, self.translate_ui('Error'),
                                messages.get(self.current_lang, messages['en']))
            return

        try:
            speed = float(text)
        except ValueError:
            messages = {
                'en': "Please enter a valid number for speed.",
                'kn': "ದಯವಿಟ್ಟು ವೇಗಕ್ಕೆ ಸರಿಯಾದ ಸಂಖ್ಯೆಯನ್ನು ನಮೂದಿಸಿ.",
                'hi': "कृपया गति के लिए सही संख्या दर्ज करें।"
            }
            QMessageBox.warning(self, self.translate_ui('Error'),
                                messages.get(self.current_lang, messages['en']))
            return

        # Overspeeding check: speed >= 100
        if speed >= 100:
            overspeed_msgs = {
                'en': "You are overspeeding. Please slow down.",
                'kn': "ನೀವು ಅತಿ ವೇಗದಲ್ಲಿ ಸಾಗುತ್ತಿದ್ದೀರಿ. ದಯವಿಟ್ಟು ವೇಗವನ್ನು ಕಡಿಮೆ ಮಾಡಿ.",
                'hi': "आप ओवरस्पीडिंग कर रहे हैं। कृपया गति कम करें।"
            }
            msg = overspeed_msgs.get(self.current_lang, overspeed_msgs['en'])
            QMessageBox.information(self, "Speed Warning", msg)
            # Speak overspeed warning in selected language
            speak(msg, self.current_lang)
        else:
            safe_msgs = {
                'en': "Your speed is within the limit.",
                'kn': "ನಿಮ್ಮ ವೇಗ ಮಿತಿಯೊಳಗೆ ಇದೆ.",
                'hi': "आपकी गति सीमा के अंदर है।"
            }
            msg = safe_msgs.get(self.current_lang, safe_msgs['en'])
            QMessageBox.information(self, "Speed Info", msg)
    # ------------------------------------------

    def use_camera(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            QMessageBox.warning(self, self.translate_ui('Error'), "Could not open camera.")
            return

        QMessageBox.information(self, self.translate_ui('Camera'), self.translate_ui("Press 'SPACE' to capture"))

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imshow(self.translate_ui("Press 'SPACE' to capture"), frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == 32:  # SPACE
                cv2.imwrite("image.jpg", frame)
                self.image_path = "image.jpg"
                break

        cap.release()
        cv2.destroyAllWindows()

        if getattr(self, 'image_path', None):
            self.image.setPixmap(QPixmap(self.image_path).scaled(300, 300, Qt.KeepAspectRatio))
            self.classify_button.setEnabled(True)
            self.predict(self.image_path)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = Window()
    sys.exit(app.exec_())
