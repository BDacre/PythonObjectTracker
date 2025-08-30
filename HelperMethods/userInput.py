#import keyboard
import os

def userInputYesNo(prompt:str=None)-> bool:
    while(True):
        user_input = str(input(prompt)).upper()

        match user_input:
            case "Y":
                return True
            case "N":
                return False
            case _:
                print("Unknown response. Please enter either Y or N")

def userInputFloat()-> float:
    while(True):
        try:
            user_input = float(input())
            return  user_input
        except:
            print("UserInputFloat.Error: Error with input. Please enter a float")

# def userInputSpecificKey(key:str="SPACE"):
#     while True:
#         print(keyboard.read_key())
#         if keyboard.read_key() == key:
#             os.system('cls' if os.name == 'nt' else 'clear')  # clears cl on all platforms
#             break

