import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import joblib
import math
from PIL import Image

st.set_page_config(page_title="ValgusAI", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=Space+Mono:wght@400;700&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;}
.stApp{background:#080e1a;color:#e2e8f0;}
.block-container{padding:0.8rem 2rem 1.5rem !important;max-width:1300px;}
#MainMenu,footer,header{visibility:hidden;}
.stDeployButton{display:none;}

/* ── Header bar ── */
.topbar{
  display:flex;align-items:center;justify-content:space-between;
  background:linear-gradient(135deg,#0c1e3e 0%,#0a1628 50%,#061020 100%);
  border:1px solid rgba(56,189,248,0.2);border-radius:18px;
  padding:1.4rem 2.2rem;margin-bottom:1rem;
  position:relative;overflow:hidden;
}
.topbar::before{
  content:'';position:absolute;top:-80px;right:-80px;
  width:300px;height:300px;
  background:radial-gradient(circle,rgba(56,189,248,0.07) 0%,transparent 70%);
  border-radius:50%;pointer-events:none;
}
.topbar::after{
  content:'';position:absolute;bottom:-60px;left:20%;
  width:200px;height:200px;
  background:radial-gradient(circle,rgba(99,102,241,0.05) 0%,transparent 70%);
  border-radius:50%;pointer-events:none;
}
.topbar-left{display:flex;flex-direction:column;gap:4px;}
.app-badge{
  font-family:'Space Mono',monospace;font-size:9px;letter-spacing:0.2em;
  text-transform:uppercase;color:#38bdf8;
  background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.2);
  padding:3px 10px;border-radius:20px;display:inline-block;
  margin-bottom:6px;width:fit-content;
}
.app-name{
  font-family:'Space Mono',monospace;font-size:2.2rem;font-weight:700;
  background:linear-gradient(135deg,#f0f9ff 0%,#bae6fd 50%,#7dd3fc 100%);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  background-clip:text;line-height:1;margin-bottom:4px;
}
.app-sub{font-size:12px;color:#475569;letter-spacing:0.03em;}
.topbar-right{text-align:right;display:flex;flex-direction:column;align-items:flex-end;gap:6px;}
.team-label{font-size:10px;color:#334155;text-transform:uppercase;letter-spacing:0.1em;}
.team-names{
  font-size:14px;font-weight:500;color:#94a3b8;line-height:1.7;
}
.team-divider{color:#1e3a5f;margin:0 6px;}
.team-college{
  font-family:'Space Mono',monospace;font-size:10px;
  color:#38bdf8;letter-spacing:0.12em;text-transform:uppercase;
  background:rgba(56,189,248,0.07);border:1px solid rgba(56,189,248,0.15);
  padding:4px 12px;border-radius:20px;margin-top:2px;
}
.pill{display:inline-flex;align-items:center;gap:5px;font-size:10px;
  padding:3px 9px;border-radius:20px;margin-left:8px;}
.pill.ok{background:rgba(52,211,153,0.1);border:1px solid rgba(52,211,153,0.3);color:#34d399;}
.pill.warn{background:rgba(251,191,36,0.1);border:1px solid rgba(251,191,36,0.3);color:#fbbf24;}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"]{background:#0d1627;border-radius:10px;
  padding:4px;border:1px solid rgba(255,255,255,0.06);gap:3px;margin-bottom:0.6rem;}
.stTabs [data-baseweb="tab"]{border-radius:8px;padding:7px 18px;
  font-weight:500;font-size:13px;color:#64748b;border:none;background:transparent;}
.stTabs [aria-selected="true"]{background:linear-gradient(135deg,#1e3a5f,#1a2f4e) !important;
  color:#38bdf8 !important;border:1px solid rgba(56,189,248,0.2) !important;}

/* ── Result card — compact ── */
.result-card{border-radius:12px;padding:0.9rem 1.2rem;text-align:center;margin-bottom:0.7rem;
  display:flex;align-items:center;gap:12px;}
.result-card.normal{background:linear-gradient(135deg,#052e16,#064e3b);border:1px solid rgba(52,211,153,0.3);}
.result-card.valgus{background:linear-gradient(135deg,#2d0a0a,#450a0a);border:1px solid rgba(248,113,113,0.3);}
.result-card.mild{background:linear-gradient(135deg,#1c1003,#2d1b00);border:1px solid rgba(251,191,36,0.3);}
.result-icon{font-size:1.8rem;flex-shrink:0;}
.result-text{text-align:left;}
.result-title{font-size:1.1rem;font-weight:600;margin:0;letter-spacing:-0.01em;}
.result-sub{font-size:11px;color:#94a3b8;margin:0;}

/* ── Angle grid — compact ── */
.angle-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:0.6rem 0;}
.angle-card{background:#0d1627;border:1px solid rgba(255,255,255,0.07);
  border-radius:10px;padding:0.7rem 0.5rem;text-align:center;}
.angle-num{font-family:'Space Mono',monospace;font-size:1.4rem;font-weight:700;line-height:1;margin-bottom:2px;}
.angle-num.normal{color:#34d399;}.angle-num.mild{color:#fbbf24;}.angle-num.valgus{color:#f87171;}
.angle-lbl{font-size:9px;color:#475569;text-transform:uppercase;letter-spacing:0.08em;}
.angle-tag{font-size:10px;margin-top:2px;}
.angle-tag.normal{color:#34d399;}.angle-tag.mild{color:#fbbf24;}.angle-tag.valgus{color:#f87171;}

/* ── Metric row ── */
.metric-row{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin:0.6rem 0;}
.metric-card{background:#0d1627;border:1px solid rgba(255,255,255,0.07);border-radius:8px;padding:0.6rem 0.9rem;}
.metric-name{font-size:9px;color:#475569;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:2px;}
.metric-val{font-family:'Space Mono',monospace;font-size:0.95rem;font-weight:700;color:#e2e8f0;}
.metric-note{font-size:9px;color:#64748b;margin-top:1px;}

/* ── Clinical note ── */
.clinical-note{background:#0d1627;border-left:3px solid #38bdf8;
  border-radius:0 8px 8px 0;padding:0.6rem 0.9rem;font-size:12px;color:#94a3b8;margin-top:0.6rem;}

/* ── Guide box ── */
.guide-box{background:#0d1627;border:1px solid rgba(255,255,255,0.07);
  border-radius:10px;padding:0.8rem 1rem;margin-bottom:0.6rem;}
.guide-title{font-size:10px;font-weight:600;color:#38bdf8;text-transform:uppercase;
  letter-spacing:0.08em;margin-bottom:0.6rem;}
.guide-step{display:flex;align-items:center;gap:8px;margin-bottom:6px;font-size:12px;color:#94a3b8;}
.step-num{width:18px;height:18px;background:rgba(56,189,248,0.1);
  border:1px solid rgba(56,189,248,0.3);border-radius:50%;display:flex;
  align-items:center;justify-content:center;font-size:10px;font-weight:600;
  color:#38bdf8;flex-shrink:0;}

/* ── Section label ── */
.slabel{font-family:'Space Mono',monospace;font-size:9px;letter-spacing:0.15em;
  text-transform:uppercase;color:#334155;margin-bottom:4px;}

/* ── Images ── */
.stImage img{border-radius:10px;border:1px solid rgba(255,255,255,0.07);}

/* ── Buttons ── */
.stButton>button{background:linear-gradient(135deg,#1e3a5f,#1a3050);
  color:#38bdf8;border:1px solid rgba(56,189,248,0.3);border-radius:8px;
  padding:0.45rem 1.5rem;font-weight:500;font-size:13px;width:100%;}
.stButton>button:hover{border-color:rgba(56,189,248,0.6);transform:translateY(-1px);}

/* ── Progress ── */
.stProgress>div>div{background:#38bdf8 !important;}

/* ── Upload ── */
[data-testid="stFileUploaderDropzone"]{background:#0d1627 !important;
  border:1.5px dashed rgba(56,189,248,0.2) !important;border-radius:10px !important;}

/* ── Reduce default streamlit gaps ── */
div[data-testid="stVerticalBlock"]>div{gap:0.4rem;}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# LOAD RESOURCES — cached so app opens fast
# ══════════════════════════════════════════════════════════════
@st.cache_resource
def load_mediapipe():
    import mediapipe as mp
    mp_pose      = mp.solutions.pose
    Pose         = mp_pose.Pose
    PoseLandmark = mp_pose.PoseLandmark
    return mp_pose, Pose, PoseLandmark

@st.cache_resource
def load_model():
    try:
        clf    = joblib.load("knee_valgus_model.pkl")
        scaler = joblib.load("knee_valgus_scaler.pkl")
        return clf, scaler, True
    except FileNotFoundError:
        return None, None, False

mp_pose, Pose, PoseLandmark = load_mediapipe()
clf, scaler, MODEL_LOADED   = load_model()

WANTED_IDX = {
    PoseLandmark.LEFT_HIP.value,   PoseLandmark.RIGHT_HIP.value,
    PoseLandmark.LEFT_KNEE.value,  PoseLandmark.RIGHT_KNEE.value,
    PoseLandmark.LEFT_ANKLE.value, PoseLandmark.RIGHT_ANKLE.value,
}
WANTED_CONNECTIONS = [
    (PoseLandmark.LEFT_HIP.value,   PoseLandmark.LEFT_KNEE.value),
    (PoseLandmark.LEFT_KNEE.value,  PoseLandmark.LEFT_ANKLE.value),
    (PoseLandmark.RIGHT_HIP.value,  PoseLandmark.RIGHT_KNEE.value),
    (PoseLandmark.RIGHT_KNEE.value, PoseLandmark.RIGHT_ANKLE.value),
    (PoseLandmark.LEFT_HIP.value,   PoseLandmark.RIGHT_HIP.value),
]


# ══════════════════════════════════════════════════════════════
# BIOMECHANICS
# ══════════════════════════════════════════════════════════════
def tibiofemoral_angle(hip, knee, ankle):
    v1    = np.array([hip[0]-knee[0],   hip[1]-knee[1]],   dtype=float)
    v2    = np.array([ankle[0]-knee[0], ankle[1]-knee[1]], dtype=float)
    cos_a = np.dot(v1,v2)/(np.linalg.norm(v1)*np.linalg.norm(v2)+1e-9)
    return round(180.0 - math.degrees(math.acos(np.clip(cos_a,-1,1))), 1)

def knee_lateral_offset(hip, knee, ankle):
    ha    = np.array([ankle[0]-hip[0], ankle[1]-hip[1]], dtype=float)
    hk    = np.array([knee[0]-hip[0],  knee[1]-hip[1]],  dtype=float)
    ha_sq = float(np.dot(ha,ha))
    if ha_sq < 1e-9: return 0.0
    proj  = (np.dot(hk,ha)/ha_sq)*ha
    return round((hk-proj)[0], 4)

def interknee_ankle_ratio(lk, rk, la, ra):
    kd = abs(rk[0]-lk[0])
    ad = abs(ra[0]-la[0])
    return round(kd/ad, 3) if ad > 1e-6 else 1.0

def combined_score(ld, rd, ltfa, rtfa, kar):
    tfa   = min(40, max(0, ((ltfa+rtfa)/2)*3))
    ratio = min(40, max(0, 1.0-kar)*80)
    off   = min(20, (max(0,ld)+max(0,-rd))*100)
    return round(tfa+ratio+off, 1)

def classify(ltfa, rtfa, kar, score):
    tfa_flag   = (ltfa+rtfa)/2 > 8
    ratio_flag = kar < 0.88
    if score >= 40 or (tfa_flag and ratio_flag):
        return ("SEVERE","valgus") if score >= 60 else ("MODERATE","valgus")
    elif score >= 20 or tfa_flag or ratio_flag:
        return "MILD","mild"
    return "NORMAL","normal"


# ══════════════════════════════════════════════════════════════
# POSE DETECTION
# ══════════════════════════════════════════════════════════════
  def detect_pose(img_bgr):
    h, w    = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    with Pose(static_image_mode=True, min_detection_confidence=0.5, model_complexity=1) as p:
      res = p.process(img_rgb)
    return (res.pose_landmarks if res.pose_landmarks else None), h, w

def run_analysis(img_bgr):
    lmarks, h, w = detect_pose(img_bgr)
    if lmarks is None: return None

    lm = lmarks.landmark
    LH,LK,LA = PoseLandmark.LEFT_HIP,  PoseLandmark.LEFT_KNEE,  PoseLandmark.LEFT_ANKLE
    RH,RK,RA = PoseLandmark.RIGHT_HIP, PoseLandmark.RIGHT_KNEE, PoseLandmark.RIGHT_ANKLE

    def vis(l): return lm[l.value].visibility
    if any(vis(l) < 0.4 for l in [LH,LK,LA,RH,RK,RA]): return None

    def n(l): return [lm[l.value].x, lm[l.value].y]
    lh,lk,la = n(LH),n(LK),n(LA)
    rh,rk,ra = n(RH),n(RK),n(RA)

    if not (lh[1]<lk[1]<la[1] and rh[1]<rk[1]<ra[1]): return None
    if abs(lh[0]-rh[0]) < 0.05: return None

    ltfa  = tibiofemoral_angle(lh,lk,la)
    rtfa  = tibiofemoral_angle(rh,rk,ra)
    ld    = knee_lateral_offset(lh,lk,la)
    rd    = knee_lateral_offset(rh,rk,ra)
    kar   = interknee_ankle_ratio(lk,rk,la,ra)
    score = combined_score(ld,rd,ltfa,rtfa,kar)
    sev, cls = classify(ltfa,rtfa,kar,score)

    conf = None
    if MODEL_LOADED:
        try:
            FCOLS = ['left_q_angle','right_q_angle','avg_q_angle',
                     'left_lateral_dev','right_lateral_dev',
                     'left_knee_hip_offset','left_knee_ankle_offset',
                     'right_knee_hip_offset','right_knee_ankle_offset','knee_ankle_ratio']
            fv = [ltfa, rtfa, (ltfa+rtfa)/2, ld, rd,
                  lk[0]-lh[0], lk[0]-la[0], rk[0]-rh[0], rk[0]-ra[0], kar]
            X    = scaler.transform([fv])
            pred = clf.predict(X)[0]
            proba= clf.predict_proba(X)[0]
            conf = proba[pred]*100
        except: pass

    return {'severity':sev,'cls':cls,'confidence':conf,
            'left_tfa':ltfa,'right_tfa':rtfa,
            'left_dev':round(ld*100,1),'right_dev':round(rd*100,1),
            'ka_ratio':kar,'score':score,'landmarks':lmarks,'h':h,'w':w}


# ══════════════════════════════════════════════════════════════
# DRAW — 6 landmarks only
# ══════════════════════════════════════════════════════════════
def draw_skeleton(img_bgr, lmarks, h, w):
    out = img_bgr.copy()
    pts = {}
    for idx in WANTED_IDX:
        lm = lmarks.landmark[idx]
        pts[idx] = (int(max(0,min(w-1,lm.x*w))), int(max(0,min(h-1,lm.y*h))))
    for a,b in WANTED_CONNECTIONS:
        cv2.line(out, pts[a], pts[b], (56,189,248), 3)
    for pt in pts.values():
        cv2.circle(out, pt, 9, (52,211,153), -1)
        cv2.circle(out, pt, 9, (255,255,255), 2)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


# ══════════════════════════════════════════════════════════════
# DISPLAY — compact, max 300px height
# ══════════════════════════════════════════════════════════════
MAX_H = 300
def show_img(img_rgb, caption=""):
    h, w = img_rgb.shape[:2]
    if h > MAX_H:
        img_rgb = cv2.resize(img_rgb,(int(w*MAX_H/h),MAX_H),interpolation=cv2.INTER_AREA)
    st.image(img_rgb, caption=caption, use_container_width=True)

def tfa_cls(v):
    return "normal" if v<5 else "mild" if v<10 else "valgus"

def show_result(r):
    sev, cls = r['severity'], r['cls']
    conf_txt = f"{r['confidence']:.0f}% conf" if r['confidence'] else "Biomechanical"
    icons  = {"NORMAL":"✓","MILD":"⚠","MODERATE":"✕","SEVERE":"✕"}
    titles = {"NORMAL":"Normal Alignment","MILD":"Mild Knock Knee",
              "MODERATE":"Moderate Knock Knee","SEVERE":"Severe Knock Knee"}
    notes  = {
        "NORMAL":   "All measurements within normal range. No valgus deformity detected.",
        "MILD":     "Mild valgus tendency. Physiotherapy and strengthening exercises recommended.",
        "MODERATE": "Moderate knock knee. Orthopaedic consultation advised.",
        "SEVERE":   "Severe valgus deformity. Orthopaedic consultation strongly recommended.",
    }

    st.markdown(f"""
    <div class="result-card {cls}">
        <div class="result-icon">{icons[sev]}</div>
        <div class="result-text">
            <div class="result-title">{titles[sev]}</div>
            <div class="result-sub">Score: {r['score']}/100 · {conf_txt}</div>
        </div>
    </div>""", unsafe_allow_html=True)

    ltc = tfa_cls(r['left_tfa'])
    rtc = tfa_cls(r['right_tfa'])
    atc = tfa_cls((r['left_tfa']+r['right_tfa'])/2)
    ll  = 'Normal' if r['left_tfa']<5 else 'Mild' if r['left_tfa']<10 else 'Knock Knee'
    rl  = 'Normal' if r['right_tfa']<5 else 'Mild' if r['right_tfa']<10 else 'Knock Knee'
    al  = 'Normal' if (r['left_tfa']+r['right_tfa'])/2<5 else 'Mild' if (r['left_tfa']+r['right_tfa'])/2<10 else 'Knock Knee'
    kar_cls = 'normal' if r['ka_ratio']>=0.88 else 'valgus'

    st.markdown(f"""
    <div class="angle-grid">
        <div class="angle-card">
            <div class="angle-num {ltc}">{r['left_tfa']}°</div>
            <div class="angle-lbl">Left TFA</div>
            <div class="angle-tag {ltc}">{ll}</div>
        </div>
        <div class="angle-card">
            <div class="angle-num {rtc}">{r['right_tfa']}°</div>
            <div class="angle-lbl">Right TFA</div>
            <div class="angle-tag {rtc}">{rl}</div>
        </div>
        <div class="angle-card">
            <div class="angle-num {kar_cls}" style="font-size:1.2rem">{r['ka_ratio']}</div>
            <div class="angle-lbl">K/A Ratio</div>
            <div class="angle-tag {kar_cls}">{'Normal' if r['ka_ratio']>=0.88 else 'Valgus'}</div>
        </div>
    </div>
    <div class="clinical-note">{notes[sev]}</div>
    <p style="font-size:10px;color:#1e293b;margin-top:4px">⚠ Screening tool only — not a clinical diagnosis</p>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TOP BAR
# ══════════════════════════════════════════════════════════════
pill = f'<span class="pill ok">● Model Active</span>' if MODEL_LOADED else '<span class="pill warn">● Q-Angle Mode</span>'

st.markdown(f"""
<div class="topbar">
  <div class="topbar-left">
    <div>
      <div class="app-name">ValgusAI {pill}</div>
      <div class="app-sub">Genu Valgum Detection · 3-Signal Biomechanical Analysis</div>
    </div>
  </div>
  <div class="topbar-right">
    <div class="team-names">Madhu Mita J D &nbsp;·&nbsp; Imrana Fathima A &nbsp;·&nbsp; Tarun SK</div>
    <div class="team-college">Sona College of Technology · Biomedical Engineering</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════
tab1, tab3 = st.tabs(["📸  Webcam", "🖼️  Image"])


# ── TAB 1 — WEBCAM ──────────────────────────────────────────
with tab1:
    c1, c2 = st.columns([1, 1.6], gap="medium")
    with c1:
        st.markdown("""
        <div class="guide-box">
          <div class="guide-title">Positioning Guide</div>
          <div class="guide-step"><div class="step-num">1</div>Stand 1–2 m from camera</div>
          <div class="guide-step"><div class="step-num">2</div>Face camera directly</div>
          <div class="guide-step"><div class="step-num">3</div>Full legs — hip to feet</div>
          <div class="guide-step"><div class="step-num">4</div>Feet shoulder-width apart</div>
          <div class="guide-step"><div class="step-num">5</div>Click Take Photo</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        cam_img = st.camera_input(" ", label_visibility="collapsed")

    if cam_img:
        img_bgr = cv2.cvtColor(np.array(Image.open(cam_img).convert("RGB")), cv2.COLOR_RGB2BGR)
        with st.spinner("Analysing…"):
            result = run_analysis(img_bgr)
        if result is None:
            st.warning("Could not detect pose. Ensure full legs are visible, facing front.")
        else:
            r1, r2, r3 = st.columns([1,1,1.2], gap="medium")
            with r1:
                st.markdown('<div class="slabel">Original</div>', unsafe_allow_html=True)
                show_img(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            with r2:
                st.markdown('<div class="slabel">Landmarks</div>', unsafe_allow_html=True)
                show_img(draw_skeleton(img_bgr, result['landmarks'], result['h'], result['w']))
            with r3:
                st.markdown('<div class="slabel">Result</div>', unsafe_allow_html=True)
                show_result(result)



# ── TAB 3 — IMAGE ───────────────────────────────────────────
with tab3:
    st.markdown('<p style="font-size:12px;color:#475569;margin:0 0 6px">Front-facing · Full legs (hip to feet) · Standing straight</p>', unsafe_allow_html=True)
    up_img = st.file_uploader(" ", type=["jpg","jpeg","png"], key="img", label_visibility="collapsed")

    if up_img:
        file_bytes = np.asarray(bytearray(up_img.read()), dtype=np.uint8)
        img_bgr    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        with st.spinner("Analysing…"):
            result = run_analysis(img_bgr)

        if result is None:
            r1, r2 = st.columns(2, gap="medium")
            with r1:
                st.markdown('<div class="slabel">Uploaded</div>', unsafe_allow_html=True)
                show_img(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            with r2:
                st.warning("Could not detect pose. Use a front-facing image with full legs visible (hip to feet). Side-view images will not work.")
        else:
            r1, r2, r3 = st.columns([1,1,1.2], gap="medium")
            with r1:
                st.markdown('<div class="slabel">Uploaded</div>', unsafe_allow_html=True)
                show_img(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            with r2:
                st.markdown('<div class="slabel">Landmarks</div>', unsafe_allow_html=True)
                show_img(draw_skeleton(img_bgr, result['landmarks'], result['h'], result['w']))
            with r3:
                st.markdown('<div class="slabel">Result</div>', unsafe_allow_html=True)
                show_result(result)
