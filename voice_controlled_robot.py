# 音声制御ロボット：マイクで「まえ」「みぎ」「ひだり」を認識してモーターを動かす
# 使用前に、モーターの電源を入れ、接続カードを読み込み、ボタンを押して接続待機状態にしてください。

import legoeducation as le
import os
import sys
import numpy as np
import sounddevice as sd
import tensorflow as tf

MODEL_PATH = "soundclassifier_with_metadata.tflite"
SAMPLE_RATE, AUDIO_LENGTH, CHANNELS = 44100, 44032, 1
PROBABILITY_THRESHOLD = 0.75
HOP_SIZE = AUDIO_LENGTH // 2
LABELS = ["hidari", "mae", "migi", "バックグラウンド ノイズ"]

card_color = le.LEGO_COLOR_RED  # 動作環境に合わせて修正
card_serial = "2313"            # 動作環境に合わせて修正
doublemotor = le.DoubleMotor()


# マイク入力デバイスを一覧表示し、使用するマイクを選択する
def select_microphone():
    devices = sd.query_devices()
    microphones = []
    print("使用可能なマイク\\n")
    for device_id, device in enumerate(devices):
        if device["max_input_channels"] > 0:
            microphones.append(device_id)
            print(f"[{len(microphones)-1}] {device['name']}    Device ID: {device_id}    Channels: {device['max_input_channels']}")

    if not microphones:
        raise RuntimeError("マイクが見つかりません")

    while True:
        try:
            number = int(input("\\n使用するマイクの番号: "))
            if 0 <= number < len(microphones):
                break
            print("正しい番号を入力してください")
        except ValueError:
            print("数字を入力してください")

    device_id = microphones[number]
    print("\\n選択したマイク:", sd.query_devices(device_id)["name"])
    return device_id


# 学習済み音声分類モデルを読み込み、入出力仕様を確認する
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("モデルファイルが見つかりません: " + MODEL_PATH)

    print("\\nモデルを読み込んでいます...")
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    input_details, output_details = interpreter.get_input_details(), interpreter.get_output_details()
    input_info, output_info = input_details[0], output_details[0]

    print("モデル読み込み完了")
    print("入力:", input_info["shape"])
    print("入力型:", input_info["dtype"])
    print("出力:", output_info["shape"])
    print("出力型:", output_info["dtype"])

    if tuple(input_info["shape"]) != (1, AUDIO_LENGTH):
        raise RuntimeError("モデルの入力サイズが想定と異なります: " + str(input_info["shape"]))
    return interpreter, input_details, output_details


# 音声データをモデルで分類し、認識結果に応じてモーターを制御する
def classify_audio(interpreter, input_details, output_details, audio_data):
    input_info, output_info = input_details[0], output_details[0]
    input_data = np.asarray(audio_data, dtype=np.float32).reshape(1, AUDIO_LENGTH)

    if input_info["dtype"] == np.float32:
        model_input = input_data
    else:
        scale, zero_point = input_info["quantization"]
        if scale == 0:
            raise RuntimeError("入力の量子化情報が不正です")
        limits = np.iinfo(input_info["dtype"])
        model_input = np.clip(np.round(input_data / scale + zero_point),
                              limits.min, limits.max).astype(input_info["dtype"])

    interpreter.set_tensor(input_info["index"], model_input)
    interpreter.invoke()
    scores = interpreter.get_tensor(output_info["index"])[0]

    if output_info["dtype"] != np.float32:
        scale, zero_point = output_info["quantization"]
        scores = (scores.astype(np.float32) - zero_point) * scale

    scores = np.asarray(scores).flatten()
    best_index = int(np.argsort(scores)[::-1][0])
    best_label, best_score = LABELS[best_index], float(scores[best_index])

    if best_score >= PROBABILITY_THRESHOLD and best_index != 3:
        print(f"【検出】 {best_label} ({best_score * 100:.2f}%)")
        if best_label == "mae":
            doublemotor.movement_move_for_time(
                time_ms=500, direction=le.MOVEMENT_DIRECTION_FORWARD, speed=20)
        elif best_label == "migi":
            doublemotor.movement_turn_for_degrees(
                degrees=45, direction=le.MOVEMENT_TURN_DIRECTION_RIGHT)
        elif best_label == "hidari":
            doublemotor.movement_turn_for_degrees(
                degrees=45, direction=le.MOVEMENT_TURN_DIRECTION_LEFT)


# ダブルモーターを接続カード経由で接続する
def connect_motor():
    try:
        print("Connecting...")
        doublemotor.connect(card_color=card_color, card_serial=card_serial)
        if doublemotor.connected:
            print("ダブルモーターに接続")
            return 0
        print("ダブルモーターに接続できませんでした。")
        return -1
    except Exception as e:
        print("Error", str(e))
        return -1


# 接続中のダブルモーターを切断する
def disconnect_motor():
    try:
        if doublemotor.connected:
            doublemotor.disconnect()
    except:
        pass


# モーター接続、マイク設定、音声取得と分類を実行する
def main():
    print(" Teachable Machine Audio")
    print(" Windows 11 Python Classifier")

    if connect_motor() < 0:
        sys.exit()

    device_id = select_microphone()
    interpreter, input_details, output_details = load_model()
    sd.check_input_settings(device=device_id, channels=CHANNELS,
                            samplerate=SAMPLE_RATE, dtype="float32")
    audio_buffer = np.empty(0, dtype=np.float32)

    try:
        with sd.InputStream(device=device_id, samplerate=SAMPLE_RATE,
                            channels=CHANNELS, dtype="float32", blocksize=2048) as stream:
            print("\\nListening...")
            while True:
                data, overflowed = stream.read(2048)
                if overflowed:
                    print("Warning: Audio overflow")

                audio_buffer = np.concatenate((audio_buffer, data[:, 0]))
                while len(audio_buffer) >= AUDIO_LENGTH:
                    classify_audio(interpreter, input_details, output_details,
                                   audio_buffer[:AUDIO_LENGTH].copy())
                    audio_buffer = audio_buffer[HOP_SIZE:]

    except KeyboardInterrupt:
        print("\\n録音を終了します")
    finally:
        disconnect_motor()
        print("プログラム終了")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\\nエラー:")
        print(e)
        sys.exit(1)
