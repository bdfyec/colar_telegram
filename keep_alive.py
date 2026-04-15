from flask import Flask
from threading import Thread

web = Flask('')

@web.route('/')
def home():
    return "Бот работает!"

def run():
    web.run(host='0.0.0.0', port=8080)

def keep_alive():
    t = Thread(target=run)
    t.daemon = True
    t.start()
