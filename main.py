import os

while True:

    print("\n===== AUDIO FAKE NEWS DETECTOR =====")
    print("1. Transcribe Audio Files")
    print("2. Extract Audio Features")
    print("3. Extract Text Features")
    print("4. Train Audio Model")
    print("5. Train Text Model")
    print("6. Train Multimodal Model")
    print("7. Evaluate Models")
    print("8. Predict New Audio")
    print("9. Exit")

    choice = input("\nEnter choice: ")

    if choice == "1":
        os.system("python src/transcribe.py")

    elif choice == "2":
        os.system("python src/audio_features.py")

    elif choice == "3":
        os.system("python src/text_features.py")

    elif choice == "4":
        os.system("python src/train_audio.py")

    elif choice == "5":
        os.system("python src/train_text.py")

    elif choice == "6":
        os.system("python src/train_multimodal.py")

    elif choice == "7":
        os.system("python src/evaluate.py")

    elif choice == "8":
        os.system("python src/predict.py")

    elif choice == "9":
        print("Exiting...")
        break

    else:
        print("Invalid choice.")