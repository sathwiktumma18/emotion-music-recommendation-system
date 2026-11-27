import numpy as np
import streamlit as st
import cv2
import pandas as pd
import os, sqlite3, hashlib, urllib.parse, random, requests
from collections import Counter
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from multilingual_songs import MULTILINGUAL_SONGS

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
CSV_PATH   = os.path.join(BASE_DIR, "muse_v3.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.h5")
HAAR_PATH  = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")
DB_PATH    = os.path.join(BASE_DIR, "users.db")

st.set_page_config(page_title="MoodTunes", page_icon="🎵", layout="wide", initial_sidebar_state="collapsed")

# ── Database ───────────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, password TEXT NOT NULL,
        youtube_api_key TEXT DEFAULT '')""")
    # Add column if upgrading old db
    try:
        conn.execute("ALTER TABLE users ADD COLUMN youtube_api_key TEXT DEFAULT ''")
    except:
        pass
    conn.commit(); conn.close()

def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

def register_user(name, email, pw):
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("INSERT INTO users (name,email,password) VALUES (?,?,?)", (name, email, hash_pw(pw)))
        conn.commit(); conn.close(); return True, "Account created!"
    except sqlite3.IntegrityError:
        return False, "Email already registered."

def login_user(email, pw):
    conn = sqlite3.connect(DB_PATH)
    row  = conn.execute("SELECT name FROM users WHERE email=? AND password=?",
                        (email, hash_pw(pw))).fetchone()
    conn.close()
    return (True, row[0]) if row else (False, "Invalid email or password.")

init_db()

# ── YouTube API search ─────────────────────────────────────────────────────────
def youtube_search(query, api_key, max_results=8):
    try:
        url = "https://www.googleapis.com/youtube/v3/search"
        params = {"part":"snippet","q":query,"type":"video","maxResults":max_results,
                  "videoCategoryId":"10","key":api_key}
        r = requests.get(url, params=params, timeout=8)
        data = r.json()
        if "error" in data:
            return [], data["error"].get("message","API Error")
        results = []
        for item in data.get("items",[]):
            vid_id = item["id"]["videoId"]
            title  = item["snippet"]["title"]
            channel= item["snippet"]["channelTitle"]
            results.append({
                "name": title, "artist": channel, "lang": "YouTube",
                "link": f"https://www.youtube.com/watch?v={vid_id}",
                "embed": f"https://www.youtube.com/embed/{vid_id}",
                "video_id": vid_id
            })
        return results, None
    except Exception as e:
        return [], str(e)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');
html,body,.stApp{background:#080810!important;font-family:'DM Sans',sans-serif;color:#e8e8f0}
.stApp::before{content:'';position:fixed;inset:0;pointer-events:none;z-index:0;
  background:radial-gradient(ellipse 80% 50% at 20% 20%,rgba(99,102,241,.13) 0%,transparent 60%),
             radial-gradient(ellipse 60% 40% at 80% 80%,rgba(236,72,153,.11) 0%,transparent 60%)}
#MainMenu,footer,header{visibility:hidden}
.block-container{padding:1rem 2rem!important;max-width:100%!important}
[data-testid="stSidebar"]{display:none}
.navbar{display:flex;align-items:center;justify-content:space-between;padding:16px 40px;
  background:rgba(8,8,16,.9);backdrop-filter:blur(20px);
  border-bottom:1px solid rgba(99,102,241,.2);border-radius:16px;margin-bottom:10px}
.navbar-brand{font-family:'Syne',sans-serif;font-size:1.5rem;font-weight:800;
  background:linear-gradient(135deg,#6366f1,#ec4899);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.avatar{width:36px;height:36px;border-radius:50%;background:linear-gradient(135deg,#6366f1,#ec4899);
  display:inline-flex;align-items:center;justify-content:center;font-weight:700;font-size:.85rem;color:white}
.auth-title{font-family:'Syne',sans-serif;font-size:2.2rem;font-weight:800;
  background:linear-gradient(135deg,#6366f1,#ec4899);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:4px}
.auth-sub{color:#7070a0;font-size:.95rem;margin-bottom:24px}
.stTextInput>div>div>input{color:#e8e8f0!important}
.stTextInput>div>div{background:rgba(255,255,255,.05)!important;border:1px solid rgba(99,102,241,.3)!important;border-radius:12px!important}
.stTextInput>div>div:focus-within{border-color:#6366f1!important;box-shadow:0 0 0 3px rgba(99,102,241,.15)!important}
.stButton>button{width:100%;background:linear-gradient(135deg,#6366f1,#8b5cf6)!important;color:white!important;
  border:none!important;border-radius:12px!important;padding:13px 24px!important;
  font-family:'Syne',sans-serif!important;font-weight:700!important;font-size:1rem!important;
  transition:all .2s!important;box-shadow:0 4px 24px rgba(99,102,241,.35)!important}
.stButton>button:hover{transform:translateY(-2px)!important;box-shadow:0 8px 32px rgba(99,102,241,.5)!important}
.hero{padding:60px 40px 40px;text-align:center}
.hero-tag{display:inline-block;background:rgba(99,102,241,.15);border:1px solid rgba(99,102,241,.4);
  color:#818cf8;font-size:.78rem;font-weight:600;letter-spacing:2px;text-transform:uppercase;
  padding:6px 18px;border-radius:100px;margin-bottom:22px}
.hero-title{font-family:'Syne',sans-serif;font-size:clamp(2.5rem,5.5vw,4.5rem);font-weight:800;
  line-height:1.1;letter-spacing:-2px;margin-bottom:18px;
  background:linear-gradient(135deg,#fff 0%,#a5b4fc 50%,#ec4899 100%);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.hero-sub{font-size:1.1rem;color:#7070a0;max-width:500px;margin:0 auto 36px;line-height:1.7}
.emotion-row{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin-bottom:40px}
.emotion-pill{background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.1);
  border-radius:100px;padding:7px 16px;font-size:.85rem;color:#a0a0c0;animation:float 3s ease-in-out infinite}
.emotion-pill:nth-child(2n){animation-delay:.4s}.emotion-pill:nth-child(3n){animation-delay:.8s}.emotion-pill:nth-child(4n){animation-delay:1.2s}
@keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-7px)}}
.waveform{display:flex;align-items:center;justify-content:center;gap:3px;height:30px;margin:8px 0 0}
.waveform span{display:block;width:3px;background:linear-gradient(to top,#6366f1,#ec4899);border-radius:3px;animation:wave 1.2s ease-in-out infinite}
.waveform span:nth-child(1){height:40%;animation-delay:.0s}.waveform span:nth-child(2){height:70%;animation-delay:.1s}
.waveform span:nth-child(3){height:55%;animation-delay:.2s}.waveform span:nth-child(4){height:90%;animation-delay:.3s}
.waveform span:nth-child(5){height:60%;animation-delay:.4s}.waveform span:nth-child(6){height:80%;animation-delay:.5s}
.waveform span:nth-child(7){height:45%;animation-delay:.6s}.waveform span:nth-child(8){height:70%;animation-delay:.7s}
.waveform span:nth-child(9){height:55%;animation-delay:.8s}.waveform span:nth-child(10){height:35%;animation-delay:.9s}
@keyframes wave{0%,100%{transform:scaleY(.4)}50%{transform:scaleY(1)}}
.scan-card{background:rgba(255,255,255,.03);border:1px solid rgba(99,102,241,.25);
  border-radius:20px;padding:32px 36px;text-align:center;box-shadow:0 0 60px rgba(99,102,241,.08)}
.scan-title{font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:700;color:#e8e8f0;margin-bottom:6px}
.scan-sub{color:#7070a0;font-size:.9rem;margin-bottom:20px}
.detected-badge{display:inline-flex;align-items:center;gap:5px;background:rgba(99,102,241,.15);
  border:1px solid rgba(99,102,241,.4);border-radius:100px;padding:5px 14px;font-size:.83rem;color:#a5b4fc;font-weight:600;margin:3px}
.lang-badge{display:inline-flex;align-items:center;background:rgba(236,72,153,.12);
  border:1px solid rgba(236,72,153,.3);border-radius:6px;padding:2px 8px;font-size:.72rem;color:#f472b6;font-weight:600;margin-left:6px}
.section-title{font-family:'Syne',sans-serif;font-size:1.7rem;font-weight:800;color:#e8e8f0;margin-bottom:4px}
.section-sub{color:#7070a0;font-size:.88rem;margin-bottom:24px}
.tab-header{display:flex;gap:8px;margin-bottom:20px}
.tab-btn{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.1);border-radius:100px;
  padding:7px 18px;font-size:.85rem;color:#a0a0c0;cursor:pointer;transition:all .2s}
.tab-btn.active{background:rgba(99,102,241,.2);border-color:rgba(99,102,241,.5);color:#a5b4fc}
.song-card{background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);
  border-radius:14px;padding:14px 18px;display:flex;align-items:center;gap:14px;transition:all .25s ease;margin-bottom:8px}
.song-card:hover{border-color:rgba(99,102,241,.4);background:rgba(99,102,241,.06);transform:translateX(4px);box-shadow:-4px 0 24px rgba(99,102,241,.12)}
.song-num{font-family:'Syne',sans-serif;font-size:1rem;font-weight:800;color:rgba(99,102,241,.35);min-width:30px}
.song-disc{width:42px;height:42px;border-radius:50%;background:linear-gradient(135deg,#6366f1,#ec4899);
  display:flex;align-items:center;justify-content:center;font-size:1.1rem;flex-shrink:0;
  animation:spin 8s linear infinite;animation-play-state:paused}
.song-card:hover .song-disc{animation-play-state:running}
@keyframes spin{to{transform:rotate(360deg)}}
.song-info{flex:1;min-width:0}
.song-name{font-weight:600;font-size:.92rem;color:#e8e8f0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;text-decoration:none;display:block}
.song-name:hover{color:#818cf8}
.song-artist{font-size:.8rem;color:#7070a0;margin-top:2px}
.yt-btn{display:inline-flex;align-items:center;gap:6px;background:#FF0000;color:white!important;
  border-radius:100px;padding:7px 15px;font-size:.8rem;font-weight:700;text-decoration:none!important;
  white-space:nowrap;transition:all .2s ease;flex-shrink:0}
.yt-btn:hover{background:#cc0000;transform:scale(1.05);box-shadow:0 4px 16px rgba(255,0,0,.4)}
.api-card{background:rgba(255,255,255,.03);border:1px solid rgba(236,72,153,.2);
  border-radius:16px;padding:20px 24px;margin-bottom:20px}
.api-card-title{font-family:'Syne',sans-serif;font-size:1rem;font-weight:700;color:#e8e8f0;margin-bottom:4px}
.api-card-sub{color:#7070a0;font-size:.83rem;margin-bottom:12px}
.alert-ok{background:rgba(16,185,129,.1);border:1px solid rgba(16,185,129,.3);color:#34d399;border-radius:12px;padding:11px 16px;font-size:.88rem;margin-bottom:14px}
.alert-err{background:rgba(239,68,68,.1);border:1px solid rgba(239,68,68,.3);color:#f87171;border-radius:12px;padding:11px 16px;font-size:.88rem;margin-bottom:14px}
.alert-info{background:rgba(99,102,241,.1);border:1px solid rgba(99,102,241,.3);color:#a5b4fc;border-radius:12px;padding:11px 16px;font-size:.88rem;margin-bottom:14px}
.divider{height:1px;background:linear-gradient(90deg,transparent,rgba(99,102,241,.3),transparent);margin:32px 0}
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
for k,v in {"logged_in":False,"user_name":"","user_email":"","page":"login",
            "detected_emotions":[],"recommendations":None,"yt_results":None,
            "playing_song":None,"active_tab":"builtin","yt_api_key":""}.items():
    if k not in st.session_state: st.session_state[k] = v

# ── Model ──────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model_weights():
    m = Sequential([
        Conv2D(32,(3,3),activation='relu',input_shape=(48,48,1)),
        Conv2D(64,(3,3),activation='relu'), MaxPooling2D((2,2)),
        Conv2D(128,(3,3),activation='relu'), MaxPooling2D((2,2)),
        Conv2D(128,(3,3),activation='relu'), MaxPooling2D((2,2)),
        Dropout(0.25), Flatten(),
        Dense(1024,activation='relu'), Dropout(0.5), Dense(7,activation='softmax')])
    m.load_weights(MODEL_PATH); return m

EMOTION_DICT  = {0:"Angry",1:"Disgusted",2:"Fearful",3:"Happy",4:"Neutral",5:"Sad",6:"Surprised"}
EMOTION_EMOJI = {"Angry":"😠","Disgusted":"🤢","Fearful":"😨","Happy":"😊","Neutral":"😐","Sad":"😢","Surprised":"😲"}
DISC_ICONS    = ["🎵","🎶","🎸","🥁","🎹","🎷","🎺","🎻"]
LANG_COLORS   = {"Telugu":"#f59e0b","Hindi":"#10b981","Tamil":"#3b82f6","Malayalam":"#8b5cf6","English":"#6366f1","YouTube":"#FF0000"}
cv2.ocl.setUseOpenCL(False)

def get_multilingual_recs(emotions, count=30):
    pool = []
    for emo in emotions:
        songs = MULTILINGUAL_SONGS.get(emo, MULTILINGUAL_SONGS["Neutral"])
        pool.extend(songs)
    random.shuffle(pool)
    # Deduplicate
    seen = set(); result = []
    for s in pool:
        key = s["name"]
        if key not in seen:
            seen.add(key); result.append(s)
    return result[:count]

def dedupe(raw):
    result=[]
    for emo,_ in Counter(raw).most_common():
        if emo not in result: result.append(emo)
    return result

def spotify_url(song,artist):
    q=urllib.parse.quote(f"{song} {artist}")
    return f"https://open.spotify.com/search/{q}"

def yt_search_url(song,artist):
    q=urllib.parse.quote(f"{song} {artist} official audio")
    return f"https://www.youtube.com/results?search_query={q}"

YT_SVG = '<svg width="13" height="13" viewBox="0 0 24 24" fill="white"><path d="M23.495 6.205a3.007 3.007 0 0 0-2.088-2.088c-1.87-.501-9.396-.501-9.396-.501s-7.507-.01-9.396.501A3.007 3.007 0 0 0 .527 6.205a31.247 31.247 0 0 0-.522 5.805 31.247 31.247 0 0 0 .522 5.783 3.007 3.007 0 0 0 2.088 2.088c1.868.502 9.396.502 9.396.502s7.506 0 9.396-.502a3.007 3.007 0 0 0 2.088-2.088 31.247 31.247 0 0 0 .5-5.783 31.247 31.247 0 0 0-.5-5.805zM9.609 15.601V8.408l6.264 3.602z"/></svg>'

# ══════════════════════════════════════════════════════════════════════════════
# PAGES
# ══════════════════════════════════════════════════════════════════════════════
def page_login():
    _,col,_ = st.columns([1,1.2,1])
    with col:
        st.markdown("<div style='height:60px'></div>",unsafe_allow_html=True)
        st.markdown("<div class='auth-title'>Welcome back 👋</div>",unsafe_allow_html=True)
        st.markdown("<div class='auth-sub'>Sign in to continue to MoodTunes</div>",unsafe_allow_html=True)
        email = st.text_input("Email address",placeholder="you@example.com",key="li_email")
        pw    = st.text_input("Password",type="password",placeholder="••••••••",key="li_pw")
        if st.button("Sign In →",key="btn_login"):
            if email and pw:
                ok,msg=login_user(email,pw)
                if ok:
                    st.session_state.update(logged_in=True,user_name=msg,user_email=email,page="app")
                    st.rerun()
                else:
                    st.markdown(f"<div class='alert-err'>❌ {msg}</div>",unsafe_allow_html=True)
            else:
                st.markdown("<div class='alert-err'>❌ Please fill all fields.</div>",unsafe_allow_html=True)
        st.markdown("<div style='height:10px'></div>",unsafe_allow_html=True)
        st.markdown("<p style='text-align:center;color:#7070a0;font-size:.88rem'>No account yet?</p>",unsafe_allow_html=True)
        if st.button("Create account →",key="go_signup"):
            st.session_state.page="signup"; st.rerun()

def page_signup():
    _,col,_ = st.columns([1,1.2,1])
    with col:
        st.markdown("<div style='height:60px'></div>",unsafe_allow_html=True)
        st.markdown("<div class='auth-title'>Create account 🎵</div>",unsafe_allow_html=True)
        st.markdown("<div class='auth-sub'>Join MoodTunes — music that matches your mood</div>",unsafe_allow_html=True)
        name  = st.text_input("Full name",placeholder="Your Name",key="su_name")
        email = st.text_input("Email address",placeholder="you@example.com",key="su_email")
        pw    = st.text_input("Password",type="password",placeholder="Min 6 characters",key="su_pw")
        conf  = st.text_input("Confirm password",type="password",placeholder="Repeat password",key="su_conf")
        if st.button("Create Account →",key="btn_signup"):
            if not all([name,email,pw,conf]):
                st.markdown("<div class='alert-err'>❌ Please fill all fields.</div>",unsafe_allow_html=True)
            elif len(pw)<6:
                st.markdown("<div class='alert-err'>❌ Password must be at least 6 characters.</div>",unsafe_allow_html=True)
            elif pw!=conf:
                st.markdown("<div class='alert-err'>❌ Passwords do not match.</div>",unsafe_allow_html=True)
            elif "@" not in email:
                st.markdown("<div class='alert-err'>❌ Enter a valid email.</div>",unsafe_allow_html=True)
            else:
                ok,msg=register_user(name,email,pw)
                if ok:
                    st.markdown(f"<div class='alert-ok'>✅ {msg} Please sign in.</div>",unsafe_allow_html=True)
                    st.session_state.page="login"; st.rerun()
                else:
                    st.markdown(f"<div class='alert-err'>❌ {msg}</div>",unsafe_allow_html=True)
        st.markdown("<div style='height:10px'></div>",unsafe_allow_html=True)
        st.markdown("<p style='text-align:center;color:#7070a0;font-size:.88rem'>Already have an account?</p>",unsafe_allow_html=True)
        if st.button("Sign in →",key="go_login"):
            st.session_state.page="login"; st.rerun()

def page_app():
    model=load_model_weights()
    initials="".join([w[0].upper() for w in st.session_state.user_name.split()[:2]])

    # Navbar
    st.markdown(f"""<div class='navbar'>
        <div class='navbar-brand'>🎵 MoodTunes</div>
        <div style='display:flex;align-items:center;gap:10px;color:#a0a0c0;font-size:.9rem'>
            Hi, {st.session_state.user_name.split()[0]}
            <div class='avatar'>{initials}</div>
        </div></div>""",unsafe_allow_html=True)

    _,_,nc3=st.columns([8,1,1])
    with nc3:
        if st.button("Logout",key="logout"):
            st.session_state.update(logged_in=False,detected_emotions=[],
                                    recommendations=None,yt_results=None,
                                    playing_song=None,page="login"); st.rerun()

    # Hero
    st.markdown("""<div class='hero'>
        <div class='hero-tag'>AI · EMOTION · MULTILINGUAL MUSIC</div>
        <div class='hero-title'>Music that feels<br>what you feel</div>
        <div class='hero-sub'>Telugu · Hindi · Tamil · English & more — we detect your emotion and recommend songs in every language.</div>
        <div class='emotion-row'>
            <span class='emotion-pill'>😠 Angry</span>
            <span class='emotion-pill'>🤢 Disgusted</span>
            <span class='emotion-pill'>😨 Fearful</span>
            <span class='emotion-pill'>😊 Happy</span>
            <span class='emotion-pill'>😐 Neutral</span>
            <span class='emotion-pill'>😢 Sad</span>
            <span class='emotion-pill'>😲 Surprised</span>
        </div>
        <div class='waveform'>
            <span></span><span></span><span></span><span></span><span></span>
            <span></span><span></span><span></span><span></span><span></span>
        </div></div>""",unsafe_allow_html=True)

    # ── YouTube API key setup (optional) ──────────────────────────────────────
    with st.expander("🔑 YouTube API Key (optional — for live search in any language)"):
        st.markdown("""<div class='api-card'>
            <div class='api-card-title'>Get free YouTube API key</div>
            <div class='api-card-sub'>Go to <b>console.cloud.google.com</b> → Create project → Enable YouTube Data API v3 → Create credentials → API Key. It's free (10,000 requests/day).</div>
        </div>""",unsafe_allow_html=True)
        api_input = st.text_input("Paste your YouTube API Key here",
                                  value=st.session_state.yt_api_key,
                                  placeholder="AIza...",key="api_key_input",type="password")
        c1,c2=st.columns(2)
        with c1:
            if st.button("💾 Save API Key",key="save_api"):
                st.session_state.yt_api_key = api_input
                st.markdown("<div class='alert-ok'>✅ API Key saved for this session!</div>",unsafe_allow_html=True)
        with c2:
            if st.button("🧪 Test API Key",key="test_api"):
                if api_input:
                    results,err=youtube_search("Telugu happy song",api_input,max_results=1)
                    if results:
                        st.markdown("<div class='alert-ok'>✅ API Key works!</div>",unsafe_allow_html=True)
                    else:
                        st.markdown(f"<div class='alert-err'>❌ {err}</div>",unsafe_allow_html=True)
                else:
                    st.markdown("<div class='alert-err'>❌ Enter an API key first.</div>",unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>",unsafe_allow_html=True)

    # ── Scan card ──────────────────────────────────────────────────────────────
    sc1,sc2,sc3=st.columns([1,3,1])
    with sc2:
        st.markdown("""<div class='scan-card'>
            <div class='scan-title'>📷 Emotion Scanner</div>
            <div class='scan-sub'>Look at your camera — detects all 7 emotions, recommends Telugu + multilingual songs</div>
        </div>""",unsafe_allow_html=True)
        st.markdown("<div style='height:12px'></div>",unsafe_allow_html=True)

        # ── In-Browser Camera & Image Scanner (Cloud & Mobile Ready) ───────────────
        cam_photo = st.camera_input("📸 Take a photo to scan emotion")
        uploaded_photo = st.file_uploader("Or upload a photo with your face", type=["jpg", "jpeg", "png"])
        
        proc_frame = None
        if cam_photo is not None:
            bytes_data = cam_photo.getvalue()
            proc_frame = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
        elif uploaded_photo is not None:
            bytes_data = uploaded_photo.getvalue()
            proc_frame = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)

        if proc_frame is not None:
            face_cascade = cv2.CascadeClassifier(HAAR_PATH)
            gray = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
            temp = []
            for (x, y, w, h) in faces:
                cv2.rectangle(proc_frame, (x, y-50), (x+w, y+h+10), (99, 102, 241), 2)
                roi = gray[y:y+h, x:x+w]
                crop = np.expand_dims(np.expand_dims(cv2.resize(roi, (48, 48)), -1), 0)
                pred = model.predict(crop, verbose=0)
                idx = int(np.argmax(pred))
                emo = EMOTION_DICT[idx]
                temp.append(emo)
                cv2.putText(proc_frame, f"{EMOTION_EMOJI.get(emo,'')} {emo}",
                            (x+5, y-55), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (99, 102, 241), 2)
            st.image(cv2.cvtColor(proc_frame, cv2.COLOR_BGR2RGB), channels="RGB", width=480)
            if temp:
                detected = dedupe(temp)
                st.session_state.detected_emotions = detected
                st.session_state.recommendations   = get_multilingual_recs(detected, count=30)
                st.session_state.yt_results        = None
                st.session_state.playing_song      = None
                if st.session_state.yt_api_key:
                    emo_str = detected[0] if detected else "Happy"
                    query   = f"Telugu {emo_str} songs 2024"
                    yt_res, err = youtube_search(query, st.session_state.yt_api_key, max_results=10)
                    if yt_res:
                        st.session_state.yt_results = yt_res
                st.markdown(f"<div class='alert-ok'>✅ Emotion detected: {', '.join(detected)}! Scroll down for your playlist 🎵</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='alert-err'>⚠️ No face detected in photo. Please ensure good lighting and face the camera.</div>", unsafe_allow_html=True)

        with st.expander("Or use live hardware webcam stream (for local desktop running)"):
            if st.button("✨  Scan Live Stream", key="scan_btn"):
                try:
                    cap=cv2.VideoCapture(0); face_cascade=cv2.CascadeClassifier(HAAR_PATH)
                    count,temp=0,[]
                    live=st.empty(); info=st.empty()
                    info.markdown("<div class='alert-ok'>⏳ Scanning… look at the camera!</div>",unsafe_allow_html=True)
                    while True:
                        ret,frame=cap.read()
                        if not ret:
                            info.markdown("<div class='alert-err'>⚠️ Cannot access hardware webcam. Please use the camera input above when running in the cloud!</div>",unsafe_allow_html=True); break
                        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                        faces=face_cascade.detectMultiScale(gray,scaleFactor=1.3,minNeighbors=5)
                        count+=1
                        for (x,y,w,h) in faces:
                            cv2.rectangle(frame,(x,y-50),(x+w,y+h+10),(99,102,241),2)
                            roi=gray[y:y+h,x:x+w]
                            crop=np.expand_dims(np.expand_dims(cv2.resize(roi,(48,48)),-1),0)
                            pred=model.predict(crop,verbose=0)
                            idx=int(np.argmax(pred)); emo=EMOTION_DICT[idx]; temp.append(emo)
                            cv2.putText(frame,f"{EMOTION_EMOJI.get(emo,'')} {emo}",
                                        (x+5,y-55),cv2.FONT_HERSHEY_SIMPLEX,0.85,(99,102,241),2)
                        live.image(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),channels="RGB",width=640)
                        if count>=25: break
                    cap.release()
                    if temp:
                        detected = dedupe(temp)
                        st.session_state.detected_emotions = detected
                        st.session_state.recommendations   = get_multilingual_recs(detected, count=30)
                        st.session_state.yt_results        = None
                        st.session_state.playing_song      = None
                        if st.session_state.yt_api_key:
                            emo_str = detected[0] if detected else "Happy"
                            query   = f"Telugu {emo_str} songs 2024"
                            yt_res, err = youtube_search(query, st.session_state.yt_api_key, max_results=10)
                            if yt_res:
                                st.session_state.yt_results = yt_res
                        info.markdown("<div class='alert-ok'>✅ Done! Scroll down for your multilingual playlist 🎵</div>",unsafe_allow_html=True)
                    else:
                        info.markdown("<div class='alert-err'>⚠️ No face detected. Try better lighting.</div>",unsafe_allow_html=True)
                except Exception as e:
                    st.markdown(f"<div class='alert-err'>⚠️ Live webcam error: {e}. Please use the photo camera above!</div>", unsafe_allow_html=True)

    # Detected emotion badges
    if st.session_state.detected_emotions:
        badges=" ".join([f"<span class='detected-badge'>{EMOTION_EMOJI.get(e,'')} {e}</span>"
                         for e in st.session_state.detected_emotions])
        st.markdown(f"<div style='text-align:center;padding:20px 0 10px'>"
                    f"<p style='color:#7070a0;font-size:.85rem;margin-bottom:10px'>DETECTED EMOTIONS</p>"
                    f"{badges}</div>",unsafe_allow_html=True)

    # ── Song Recommendations ───────────────────────────────────────────────────
    if st.session_state.recommendations:
        st.markdown("<div class='divider'></div>",unsafe_allow_html=True)
        st.markdown("<div class='section-title'>🎶 Your Multilingual Mood Playlist</div>",unsafe_allow_html=True)

        # Language filter
        all_langs = list(set(s["lang"] for s in st.session_state.recommendations))
        all_langs.sort()
        lang_filter = st.multiselect(
            "Filter by language",
            options=["All"] + all_langs,
            default=["All"],
            key="lang_filter"
        )
        filtered = st.session_state.recommendations
        if lang_filter and "All" not in lang_filter:
            filtered = [s for s in filtered if s["lang"] in lang_filter]

        st.markdown(f"<div class='section-sub'>Showing {len(filtered)} songs — Telugu · Hindi · Tamil · English · more</div>",unsafe_allow_html=True)

        for idx, song in enumerate(filtered, start=1):
            disc   = DISC_ICONS[idx % len(DISC_ICONS)]
            yt_url = yt_search_url(song["name"], song["artist"])
            sp_url = spotify_url(song["name"], song["artist"])
            lang_color = LANG_COLORS.get(song["lang"], "#6366f1")
            lc,rc = st.columns([3,2])
            with lc:
                st.markdown(f"""<div class='song-card'>
                    <span class='song-num'>#{idx:02d}</span>
                    <div class='song-disc'>{disc}</div>
                    <div class='song-info'>
                        <a href='{song["link"]}' target='_blank' class='song-name'>{song["name"]}
                            <span style='display:inline-block;background:rgba({lang_color.replace("#","")},0.15);
                                border:1px solid {lang_color}40;border-radius:6px;padding:1px 7px;
                                font-size:.7rem;color:{lang_color};font-weight:700;margin-left:6px;vertical-align:middle'>
                                {song["lang"]}
                            </span>
                        </a>
                        <div class='song-artist'>🎤 {song["artist"]}</div>
                    </div>
                </div>""",unsafe_allow_html=True)
            with rc:
                pc1,pc2 = st.columns(2)
                with pc1:
                    st.markdown(f"<a href='{yt_url}' target='_blank' class='yt-btn'>{YT_SVG} YouTube</a>",unsafe_allow_html=True)
                with pc2:
                    st.markdown(f"<a href='{sp_url}' target='_blank' style='display:inline-flex;align-items:center;gap:5px;background:#1DB954;color:white;border-radius:100px;padding:7px 14px;font-size:.8rem;font-weight:700;text-decoration:none'>🎵 Spotify</a>",unsafe_allow_html=True)
            st.markdown("<div style='height:2px'></div>",unsafe_allow_html=True)

        # ── YouTube API Live Search ────────────────────────────────────────────
        if st.session_state.yt_api_key:
            st.markdown("<div class='divider'></div>",unsafe_allow_html=True)
            st.markdown("<div class='section-title'>🔴 Live YouTube Search</div>",unsafe_allow_html=True)
            st.markdown("<div class='section-sub'>Search any Telugu, Hindi, Tamil or English songs live from YouTube</div>",unsafe_allow_html=True)

            sc1,sc2,sc3 = st.columns([3,1,1])
            with sc1:
                yt_query = st.text_input("Search YouTube",
                    placeholder="e.g. Telugu sad songs 2024, Sid Sriram songs...",
                    key="yt_search_input")
            with sc2:
                st.markdown("<div style='height:28px'></div>",unsafe_allow_html=True)
                if st.button("🔍 Search",key="yt_search_btn"):
                    if yt_query:
                        with st.spinner("Searching YouTube..."):
                            results,err = youtube_search(yt_query, st.session_state.yt_api_key, max_results=10)
                            if results:
                                st.session_state.yt_results = results
                            else:
                                st.markdown(f"<div class='alert-err'>❌ {err}</div>",unsafe_allow_html=True)
            with sc3:
                st.markdown("<div style='height:28px'></div>",unsafe_allow_html=True)
                # Quick search buttons
                emo = st.session_state.detected_emotions[0] if st.session_state.detected_emotions else "Happy"
                if st.button(f"🎯 Telugu {emo}",key="quick_telugu"):
                    with st.spinner("Searching..."):
                        results,err = youtube_search(f"Telugu {emo} songs 2024",
                                                     st.session_state.yt_api_key, max_results=10)
                        if results: st.session_state.yt_results = results

            if st.session_state.yt_results:
                st.markdown("<div style='height:12px'></div>",unsafe_allow_html=True)
                for idx, song in enumerate(st.session_state.yt_results, start=1):
                    disc = DISC_ICONS[idx % len(DISC_ICONS)]
                    lc,rc = st.columns([3,2])
                    with lc:
                        st.markdown(f"""<div class='song-card'>
                            <span class='song-num'>#{idx:02d}</span>
                            <div class='song-disc'>{disc}</div>
                            <div class='song-info'>
                                <a href='{song["link"]}' target='_blank' class='song-name'>{song["name"][:60]}
                                    <span style='display:inline-block;background:rgba(255,0,0,.1);
                                        border:1px solid rgba(255,0,0,.3);border-radius:6px;padding:1px 7px;
                                        font-size:.7rem;color:#FF0000;font-weight:700;margin-left:6px;vertical-align:middle'>
                                        YouTube
                                    </span>
                                </a>
                                <div class='song-artist'>📺 {song["artist"]}</div>
                            </div>
                        </div>""",unsafe_allow_html=True)
                    with rc:
                        if st.button(f"▶ Play #{idx}",key=f"yt_play_{idx}"):
                            st.session_state.playing_song = None if st.session_state.playing_song==f"yt_{idx}" else f"yt_{idx}"
                        if st.session_state.playing_song==f"yt_{idx}":
                            st.components.v1.iframe(song["embed"]+"?autoplay=1",height=200)
                    st.markdown("<div style='height:2px'></div>",unsafe_allow_html=True)
        else:
            st.markdown("""<div class='alert-info' style='margin-top:20px'>
                💡 <b>Add a YouTube API Key</b> above to enable live search for any Telugu, Hindi, Tamil song in real time!
                It's free — 10,000 searches/day. <a href='https://console.cloud.google.com' target='_blank' style='color:#a5b4fc'>Get key here →</a>
            </div>""",unsafe_allow_html=True)

# ── Router ─────────────────────────────────────────────────────────────────────
if not st.session_state.logged_in:
    page_signup() if st.session_state.page=="signup" else page_login()
else:
    page_app()
