# 音声制御ロボット Voice controlled robot
# マイクの音声で「まえ」と「みぎ」と「ひだり」を認識します。
                         
# CS&AIセットのダブルモーターを使用します
# (1)モーターの電源を入れる。
# (2)接続カードを読み込む。
# (3)モーターのボタンを押して接続待機状態にする（ボタンが点滅）。

import legoeducation as le
import os
import sys
import numpy as np
import sounddevice as sd
import tensorflow as tf

# Teachable machineで学習済みのモデルが必要。
MODEL_PATH = "soundclassifier_with_metadata.tflite"

# モデルの入力仕様
SAMPLE_RATE = 44100
AUDIO_LENGTH = 44032
CHANNELS = 1

# 検出確率のしきい値
PROBABILITY_THRESHOLD = 0.75

# 50%ずつ音声データをずらして分類
HOP_SIZE = AUDIO_LENGTH // 2

# モデルに登録されているクラス名
LABELS = [
    "hidari",
    "mae",
    "migi",
    "バックグラウンド ノイズ"
]

# 接続カードの情報を設定
card_color = le.LEGO_COLOR_RED  # 動作環境に合わせて修正
card_serial = '2313'            # 動作環境に合わせて修正

# DoubleMotor
doublemotor = le.DoubleMotor()
connected = False


#---- マイク選択
def select_microphone():
    devices = sd.query_devices()
    microphones = []

    print("使用可能なマイク\n")
    for device_id, device in enumerate(devices):

        if device["max_input_channels"] > 0:
            microphones.append(device_id)

            tempstr = f"[{len(microphones)-1}] "
            tempstr += f"{device['name']}"
            tempstr += f"    Device ID: {device_id}"
            tempstr += f"    Channels: "
            tempstr += f"{device['max_input_channels']}"
            print(tempstr)

    if not microphones:
        raise RuntimeError("マイクが見つかりません")

    while True:
        try:
            number = int(
                input("\n使用するマイクの番号: ")
            )

            if 0 <= number < len(microphones):
                break

            print("正しい番号を入力してください")

        except ValueError:
            print("数字を入力してください")

    device_id = microphones[number]
    print(
        "\n選択したマイク:",
        sd.query_devices(device_id)["name"]
    )
    return device_id

#---- モデル読み込み
def load_model():
    if not os.path.exists(MODEL_PATH):

        raise FileNotFoundError(
            "モデルファイルが見つかりません: "
            + MODEL_PATH
        )

    print("\nモデルを読み込んでいます...")

    interpreter = tf.lite.Interpreter(
        model_path=MODEL_PATH
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_info = input_details[0]
    output_info = output_details[0]

    print("モデル読み込み完了")
    print("入力:", input_info["shape"])
    print("入力型:", input_info["dtype"])
    print("出力:", output_info["shape"])
    print("出力型:", output_info["dtype"])

    # モデル仕様の確認
    if tuple(input_info["shape"]) != (1, AUDIO_LENGTH):

        raise RuntimeError(
            "モデルの入力サイズが想定と異なります: "
            + str(input_info["shape"])
        )

    return interpreter, input_details, output_details


#---- 音声分類
def classify_audio(
    interpreter,
    input_details,
    output_details,
    audio_data
):

    input_info = input_details[0]
    output_info = output_details[0]

    # 入力データの形式を調整
    input_data = np.asarray(
        audio_data,
        dtype=np.float32
    ).reshape(1, AUDIO_LENGTH)

    # 入力テンソルへ変換
    if input_info["dtype"] == np.float32:
        model_input = input_data

    else:
        scale, zero_point = input_info["quantization"]

        if scale == 0:
            raise RuntimeError("入力の量子化情報が不正です")

        model_input = np.round(
            input_data / scale + zero_point
        )

        limits = np.iinfo(input_info["dtype"])

        model_input = np.clip(
            model_input,
            limits.min,
            limits.max
        ).astype(input_info["dtype"])

    interpreter.set_tensor(
        input_info["index"],
        model_input
    )

    # 推論
    interpreter.invoke()

    # 結果取得
    scores = interpreter.get_tensor(
        output_info["index"]
    )[0]

    # 出力が量子化されている場合
    if output_info["dtype"] != np.float32:
        scale, zero_point = output_info["quantization"]

        scores = (
            scores.astype(np.float32) - zero_point
        ) * scale

    scores = np.asarray(scores).flatten()

    # 表示
    order = np.argsort(scores)[::-1]

#    print("\n" + "=" * 45)
#    print("音声分類結果")
#    for index in order:
#        label = LABELS[index]
#        score = float(scores[index])
#        print( f"{label:<25} {score * 100:6.2f}%" )

    # 最大確率のクラスを取得
    best_index = int(order[0])
    best_label = LABELS[best_index]
    best_score = float(scores[best_index])

    if best_score >= PROBABILITY_THRESHOLD and best_index != 3: 
        print(
            f"【検出】 {best_label} "
            f"({best_score * 100:.2f}%)"
        )
        # モーター制御
        if best_label=="mae":
            doublemotor.movement_move_for_time(
                time_ms=500,
                direction=le.MOVEMENT_DIRECTION_FORWARD,
                speed=20)

        if best_label=="migi":
            doublemotor.movement_turn_for_degrees(
                degrees=45,
                direction=le.MOVEMENT_TURN_DIRECTION_RIGHT)

        if best_label=="hidari":
            doublemotor.movement_turn_for_degrees(
                degrees=45,
                direction=le.MOVEMENT_TURN_DIRECTION_LEFT)

#---- モーターと接続
def connect_motor():
    try:        
        print('Connecting...')

        doublemotor.connect(
            card_color=card_color,
            card_serial=card_serial
        )

        if doublemotor.connected:
            print('ダブルモーターに接続')
            return 0
        else:
            print('ダブルモーターに接続できませんでした。')
            return -1

    except Exception as e:
        print('Error', str(e))
        return -1

#---- モーターと切断
def disconnect_motor():
    try:
        if doublemotor.connected:
            doublemotor.disconnect()
    except:
        pass


#---- メイン処理
def main():
    print(" Teachable Machine Audio")
    print(" Windows 11 Python Classifier")

    # モーターと接続
    if connect_motor() < 0:
        sys.exit()

    # マイク選択
    device_id = select_microphone()

    # モデル読み込み
    interpreter, input_details, output_details = (
        load_model()
    )

    # マイクの仕様確認
    sd.check_input_settings(
        device=device_id,
        channels=CHANNELS,
        samplerate=SAMPLE_RATE,
        dtype="float32"
    )

    # 音声バッファ
    audio_buffer = np.empty(
        0,
        dtype=np.float32
    )

    # 録音開始
    try:
        with sd.InputStream(
            device=device_id,
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            blocksize=2048
        ) as stream:

            print("\nListening...")

            while True:
                # マイクから音声取得
                data, overflowed = stream.read(2048)

                if overflowed:
                    print("Warning: Audio overflow")

                # モノラル音声に変換
                new_audio = data[:, 0]

                # バッファへ追加
                audio_buffer = np.concatenate(
                    (audio_buffer, new_audio)
                )

                # 必要な音声長が確保できたら推論
                while len(audio_buffer) >= AUDIO_LENGTH:

                    current_audio = audio_buffer[
                        :AUDIO_LENGTH
                    ].copy()

                    classify_audio(
                        interpreter,
                        input_details,
                        output_details,
                        current_audio
                    )

                    # 50%ずらす
                    audio_buffer = audio_buffer[
                        HOP_SIZE:
                    ]

    except KeyboardInterrupt:
        print("\n録音を終了します")

    finally:
        disconnect_motor()
        print("プログラム終了")


#----
if __name__ == "__main__":

    try:
        main()

    except Exception as e:
        print("\nエラー:")
        print(e)

        sys.exit(1)
