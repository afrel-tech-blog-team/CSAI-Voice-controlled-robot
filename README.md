# 音声制御ロボット Voice controlled robot
## Overview

<img width="701" height="549" alt="zu01" src="https://github.com/user-attachments/assets/d9b700c3-1ffd-4c8a-955d-e9b129a8decb" />

マイクからの音声入力でロボットを制御します。

「まえ」と「みぎ」と「ひだり」という音声を認識します。

Windowsパソコン、CS&AIのダブルモーター、マイクが必要です。

## 処理の流れ

マイクから約0.046秒ずつ音をサンプリングして、バッファに蓄積し続けます。
バッファの容量が約1秒になったら、TensorFlowを使って音声認識を行います。学習モデルの単語は約1秒です。
認識の結果によってモーターを動かします。
認識後、バッファの前半の約0.5秒ぶんを捨てて、音のサンプリングを再開します。音の区切りが合わない場合はうまく認識できません。

## Files

・voice_controlled_robot.py：プログラムです。動作環境に合わせて「card_color」「card_serial」を修正してください。

・soundclassifier_with_metadata.tflite：学習したモデル。プロジェクトをエクスポートしたファイルです。

・project.tm：Teachable Machineのプロジェクトファイル。

## Movie

https://www.youtube.com/watch?v=MCyW6Y3JoW0

## ライセンス

・当プログラムの著作権は株式会社アフレルと松原拓也に帰属します。

・当プログラムの商用利用は禁止します。

・当プログラムの動作保証とサポートはいたしかねます。

AFREL TECH BLOG Webサイト

https://afrel.co.jp/techblog/
