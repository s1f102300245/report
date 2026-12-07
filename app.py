from itertools import filterfalse
import streamlit as st
from audio_recorder_streamlit import audio_recorder
import numpy as np
import pandas as pd
from datetime import datetime
import parselmouth
import os
import re
from funasr import AutoModel
import pykakasi

record_dir = "record"
selected_script = "user"
emotion=''
emotion_code=''
quote=''
stats_df = pd.read_csv('emotion_summary.csv')
data={
    'anger':{'ああ？どうしてこんなに荒々しい態度をとるんだ？落ち着いて話を聞けばいいのに。':{'number':'01'},
              'ええ、卑怯者め！人を裏切るなんて、どうしてそんなに卑しいことができるんだ！':{'number':'06'},
              'おい！失礼な態度は許されないぞ。謝罪して反省しなさい。':{'number':'11'},
              'このー！いくら争っても仕方がないと思わないか？和解しなさい。':{'number':'20'}
              },
    'sad':{'あーあ、昨日の事故で大切な車が全損になっちゃった。もうどうしようもないよ。':{'number':'01'},
           'うう、スマホの容量不足で写真を撮れなくなってしまった。思い出を残すことができなくて残念でした。':{'number':'16'},
           'えーん、私は歌が大好きなのに、なぜこんなに音痴なんだろう。歌うたびに落ち込んでしまう。':{'number':'31'},
           'はぁー、今日も寝坊してしまって、会社に遅刻しちゃった':{'number':'43'}
        },
    'happy':{'あはは、昨日の授賞式で私の友達が最優秀女優賞を受賞したんだ！本当に素晴らしい演技だったよ。':{'number':'02'},
           'イエーイ！今日は手頃な価格で美味しい食事を楽しめたんだ！':{'number':'05'},
           'よし、最後のピッチャー交代が功を奏して、我がチームは逆転勝利を手にした！感動的な瞬間だったな。':{'number':'36'},
           'わーい、私の代表作が出版されたよ！これで私の作品がたくさんの人に読まれるんだ！':{'number':'43'}
           },
    'surprise':{'あれ、あのクイズ番組で優勝したのは彼だったの？ビックリ！':{'number':'07'},
           'うそ！このワインの試飲は無料なの？こんなに美味しいワインが無料で試飲できるなんて信じられない！':{'number':'13'},
           'おお、この店はリニューアルされたんですか？内装が全然違いますね！':{'number':'27'},
           'わあ、彼のチェンジアップの球速がこんなに速くなるなんて驚きです！':{'number':'47'}
           }
    }
st.session_state.option=''
result=''
confirmed_option=''
confirmed_result=''
select = True
take_filename=''

def evaluate_speech(emotion,user_dur,user_f0,user_db,stats_df):
    row = stats_df[stats_df['感情'] == emotion]
    row = row.iloc[0]
    
    z_dur = (user_dur - row['len/time_mean']) / row['len/time_std'] if row['len/time_std'] > 0 else 0
    z_f0  = (user_f0  - row['F0_range_mean']) / row['F0_range_std'] if row['F0_range_std'] > 0 else 0
    z_db  = (user_db  - row['音圧平均値_dB_mean']) / row['音圧平均値_dB_std'] if row['音圧平均値_dB_std'] > 0 else 0

    items = [
        {
            'name': '発話時間',
            'label': '発話時間',
            'abs_z': abs(z_dur),
            'z': z_dur,
            'pos_action': 'ゆっくり',
            'neg_action': '速く'
        },
        {
            'name': '抑揚',
            'label': '抑 揚',
            'abs_z': abs(z_f0),
            'z': z_f0,
            'neg_action': 'メリハリをつけて',
            'pos_action': 'メリハリを抑えて'
        },
        {
            'name': '声量',
            'label': '声 量',
            'abs_z': abs(z_db),
            'z': z_db,
            'neg_action': '声を大きく',
            'pos_action': '声を小さく'
        }
    ]
    focus_items = [item for item in items if item['abs_z'] > 1.9]
    near_items  = [item for item in items if item['abs_z'] <= 1.9]

    focus_items = sorted(focus_items, key=lambda x: x['abs_z'], reverse=True)
    
    st.write("優先度順練習ポイント")
    ranks = ["今回の重点練習ポイント", "次に意識したいポイント", "余裕があれば意識したいポイント"]
    if not focus_items:
        st.write("すべての項目が参考音声に近い状態です！")
    else:
        for i, item in enumerate(focus_items):
            rank_str = ranks[i] if i < len(ranks) else "その他の練習ポイント"
            action = item['pos_action'] if item['z'] > 0 else item['neg_action']
            st.write(f"  {rank_str} : {item['name']} -> 【{action}】話してみましょう")

    if near_items:
        st.write('その他')
        for item in near_items:
            st.write(f"・{item['label']}：参考音声に近い状態です！")

@st.cache_resource
def load_asr_model():
    return AutoModel(
        model="iic/SenseVoiceSmall",
        device="cpu",
        disable_update=True,
    )

def transcribe_audio(audio_path: str) -> str:
    model = load_asr_model()
    res = model.generate(
        input=audio_path,
        language="ja",
        use_itn=True,
        ban_emo_unk=True,
        disable_pbar=True,
    )
    raw_text = res[0]["text"]
    clean_text = re.sub(r"<\|.*?\|>", "", raw_text).strip()
    return re.sub(r"\s+", "", clean_text)

def trans(audio):
    kks = pykakasi.kakasi().convert(audio)
    hira = ''.join([item['hira'] for item in kks])
    st.write(kks)
    pattern = r'[！？。、．，・「」『』（）\(\)\s ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ]'
    cleaned = re.sub(pattern, '',hira )
    return cleaned

if "page" not in st.session_state:
    st.session_state.page = "home"

if  st.session_state.page == "home":
    st.title("感情を選択してください")
    col1,col2=st.columns(2)
    col3,col4=st.columns(2)
    with col1:
        if st.button("怒り",use_container_width=True):
           st.session_state.emotion = '怒り'
           st.session_state.emotion_code='anger'
           st.session_state.page = "line"
           st.rerun()
    with col2:
        if st.button("悲しみ",use_container_width=True):
            st.session_state.emotion = '悲しみ'
            st.session_state.emotion_code='sad'
            st.session_state.page = "line"
            st.rerun()
    with col3:
        if st.button("喜び",use_container_width=True):
            st.session_state.emotion = '喜び'
            st.session_state.emotion_code='happy'
            st.session_state.page = "line"
            st.rerun()
    with col4:
        if st.button("驚き",use_container_width=True):
            st.session_state.emotion = '驚き'
            st.session_state.emotion_code='surprise'
            st.session_state.page = "line"
            st.rerun()


elif st.session_state.page == "line":
    st.title("セリフを選択してください")
    st.write("あなたが選んだ感情：",st.session_state.emotion)
    option = st.selectbox('クリックしてセリフを選択',
        list(data[st.session_state.emotion_code].keys())
        )
    result=data[st.session_state.emotion_code][option]
    col1, col2 = st.columns(2)
    with col1:
        btn_decide = st.button("決定",use_container_width=True,type="primary")
    with col2:
        btn_custom = st.button("自分で用意する",use_container_width=True)
    if btn_decide or btn_custom:
        st.session_state.select = btn_decide
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.session_state.script_id = selected_script
        script_name = os.path.splitext(selected_script)[0]
        dir_path = os.path.join(record_dir, f"{script_name}_{timestamp}")
        os.makedirs(dir_path, exist_ok=True)
        st.session_state.session_dir = dir_path
        st.session_state.history = []
        st.session_state.take_num = 1
        st.session_state.page = "practice"
        if btn_decide:
            st.session_state.confirmed_option = option
            st.session_state.confirmed_result = result
        st.rerun()
    if st.button("感情選択に戻る",use_container_width=True):
        st.session_state.page = "home"
        st.rerun()

elif st.session_state.page == "practice":
    
    st.markdown("""
        <style>
        div[data-testid="stTextInput"] label {
           margin-bottom: 4px;
        }
        div[data-testid="stTextInput"] label p {
        font-size: 16px;
        color: #31333F;
        }
        div[data-testid="stTextInput"] div[data-baseweb="input"] {
        background-color: #F0F2F6;
        border-radius: 10px;
        border: none;
        border-left: 5px solid #4F8BF9;
        padding: 12px 16px;
        min-height: 58px;
        }
        div[data-testid="stTextInput"] input {
        font-size: 18px;
        font-weight: 600;
        color: #1F2937;
        }
        </style>
    """, unsafe_allow_html=True)
    st.title("セリフを練習してください")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("感情を選択しなおす",use_container_width=True):
            st.session_state.page = "home"
            st.rerun()
    with col2:
        if st.button("セリフを選択しなおす",use_container_width=True):
            st.session_state.page = "line"
            st.rerun()
   
    st.write("あなたが選んだ感情：",st.session_state.emotion)
    if st.session_state.select == True:
        st.write("あなたが選んだセリフ")
        st.markdown(f"""
        <div style="
        background-color: #F0F2F6;
        padding: 16px 20px;
        border-radius: 10px;
        border-left: 5px solid #4F8BF9;
        font-size: 18px;
        font-weight: 600;
        color: #1F2937;
        margin-bottom: 16px;
        ">
        {st.session_state.confirmed_option}
        </div>
        """, unsafe_allow_html=True)
        with st.expander("お手本音声を聴く", expanded=False):
            col1,col2=st.columns(2)
            col3,col4=st.columns(2)
            with col1:
                st.audio(f'file/{st.session_state.emotion_code}/F1_{st.session_state.emotion_code}_regular_{st.session_state.confirmed_result["number"]}.wav')
            with col2:
                st.audio(f'file/{st.session_state.emotion_code}/F2_{st.session_state.emotion_code}_regular_{st.session_state.confirmed_result["number"]}.wav')
            with col3:
                st.audio(f'file/{st.session_state.emotion_code}/M1_{st.session_state.emotion_code}_regular_{st.session_state.confirmed_result["number"]}.wav')
            with col4:
                st.audio(f'file/{st.session_state.emotion_code}/M2_{st.session_state.emotion_code}_regular_{st.session_state.confirmed_result["number"]}.wav')
    if st.session_state.select == False:
       custom_line = st.text_input(
        "あなたのセリフ",
        placeholder="ここにセリフを入力してください"
        )
    with st.container(height=400, border=True):
        st.write("練習開始")
        if "history" not in st.session_state:
            st.session_state.history = []  # 完了したテイクの情報を溜める箱
        if "take_num" not in st.session_state:
            st.session_state.take_num = 1

        for item in st.session_state.history:
            st.subheader(f"【Take {item['take']}】（完了）")
            st.audio(item["audio"], format="audio/wav")  # 録音した音声プレイヤーを残す
        
            st.write('文字起こし：',item["transcript"])
            st.write('※文字起こしは正確でない場合があります')
            st.write("--- 判定結果 ---")
        # 保存しておいた数値で評価関数を再表示（または保存したテキストを表示）
            evaluate_speech(
            emotion=st.session_state.emotion_code,
            user_dur=item["speech_rate"],
            user_f0=item["f0"],
            user_db=item["db"],
            stats_df=stats_df
            )
            st.divider()
        current_take = st.session_state.take_num
        recorder_key = f"recorder_{current_take}"
        st.subheader(f"【Take {current_take}】")
        audio_value = st.audio_input(
        "マイクボタンを押して録音してください",
        key=recorder_key
        )
        if audio_value is not None:
            st.audio(audio_value)

        # 評価を実行するボタン
            col5,col6 = st.columns(2)
            with col5:
                if st.button("このテイクを評価して次へ進む", key=f"eval_btn_{current_take}", type="primary",use_container_width=True):
                    take_filename = os.path.join(st.session_state.session_dir, f"take{current_take}.wav")
                    audio_bytes = audio_value.getvalue()

                    with open(take_filename, "wb") as f:
                        f.write(audio_bytes)

                    sound = parselmouth.Sound(take_filename)

                    audio = sound.values[0]
                    times = sound.xs()

                    threshold = 0.01

                    active = np.where(np.abs(audio) > threshold)[0]

                    if len(active) > 0:
                        start_time = times[active[0]]
                        end_time = times[active[-1]]
                        duration = end_time - start_time
                    else:
                        duration = sound.get_total_duration()

                    pitch = sound.to_pitch()
                    nonzero_pitch = pitch.selected_array["frequency"][pitch.selected_array["frequency"] > 0]
                    f0_range = (np.percentile(nonzero_pitch, 95) - np.percentile(nonzero_pitch, 5)) if len(nonzero_pitch) > 0 else 0
                        
                    intensity = sound.to_intensity()
                    valid_intensity = intensity.values[0][intensity.values[0] > 0]
                    mean_intensity = float(valid_intensity.mean()) if len(valid_intensity) > 0 else 0
                    transcript = transcribe_audio(take_filename)
                    transration = trans(transcript)
                    count = len(transration)
                    rate = (count/duration) if duration > 0 else 0.0

                    # 結果を履歴リスト（history）に追加して保存！
                    st.session_state.history.append({
                    "take": current_take,
                    "audio": audio_value,
                    "f0": f0_range,
                    "db": mean_intensity,
                    "transcript": transcript,
                    "speech_rate": rate,
                    })

                   # テイク番号を1つ増やして画面を再描画する
                    st.session_state.take_num += 1
                    st.rerun()
            with col6:
                if st.button("もう一度録音する", key=f"retry_btn_{current_take}",use_container_width=True):
                # 現在のレコーダーのデータをsession_stateから消してからrerunする
                    if recorder_key in st.session_state:
                        del st.session_state[recorder_key]
                    st.rerun()
