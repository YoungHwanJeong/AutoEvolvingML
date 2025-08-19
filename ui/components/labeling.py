import streamlit as st
from PIL import Image, ImageDraw, ImageFont
import os
from streamlit_drawable_canvas import st_canvas
from .labeling_utils import save_labels_dual, load_labels, get_versions, create_new_version, get_label_distribution, get_total_label_count
import cv2
import tempfile
import glob
from ml.hf_models_list import get_yolo_models
import threading
import time

# 클래스 매핑 예시
CLASS_MAP = {"person": 0, "car": 1, "bicycle": 2, "dog": 3, "cat": 4}

IMAGES_DIR = "data/images"
CLASSES = ["person", "car", "bicycle", "dog", "cat"]  # 예시 클래스
DATA_SOURCES = ["이미지 폴더", "비디오 파일"]
MODEL_DIR = "models"  # 모델 버전별 폴더 경로

def load_image_list():
    if not os.path.exists(IMAGES_DIR):
        os.makedirs(IMAGES_DIR, exist_ok=True)
    return [f for f in os.listdir(IMAGES_DIR) if f.lower().endswith(('.jpg', '.png'))]

def draw_boxes(image, boxes, highlight_idx=None):
    img = image.copy()
    draw = ImageDraw.Draw(img)
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box["bbox"]
        cls = box["class"]
        color = "red" if i != highlight_idx else "blue"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3 if i == highlight_idx else 2)
        draw.text((x1, y1), cls, fill=color)
    return img

def draw_boxes_with_scores(image, boxes, scores=None, color="red"):
    img = image.copy()
    draw = ImageDraw.Draw(img)
    font = None
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        font = None
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box["bbox"]
        cls = box["class"]
        label = f"{cls}"
        if scores is not None:
            label += f" ({scores[i]:.2f})"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        draw.text((x1, y1), label, fill=color, font=font)
    return img

def get_video_frames(video_path, max_frames=100):
    frames = []
    cap = cv2.VideoCapture(video_path)
    count = 0
    while cap.isOpened() and count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frames.append(img)
        count += 1
    cap.release()
    return frames

def get_model_versions():
    if not os.path.exists(MODEL_DIR):
        return []
    return [os.path.basename(f) for f in glob.glob(os.path.join(MODEL_DIR, "*")) if os.path.isdir(f)]

# RTSP 영상 저장 스레드
class RTSPSaver:
    def __init__(self):
        self.running = False
        self.thread = None
    def start(self, rtsp_url, save_dir, interval=5):
        self.running = True
        self.thread = threading.Thread(target=self._run, args=(rtsp_url, save_dir, interval))
        self.thread.start()
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join()
    def _run(self, rtsp_url, save_dir, interval):
        cap = cv2.VideoCapture(rtsp_url)
        idx = 0
        while self.running:
            ret, frame = cap.read()
            if ret:
                img_path = os.path.join(save_dir, f"rtsp_{int(time.time())}_{idx}.jpg")
                cv2.imwrite(img_path, frame)
                idx += 1
            time.sleep(interval)
        cap.release()

rtsp_saver = RTSPSaver()

def show():
    st.title("라벨링 스튜디오")
    # RTSP 주소 입력 및 영상 저장 제어 UI
    st.markdown("#### RTSP 영상 저장")
    rtsp_url_input = st.text_input("RTSP 주소 입력", key="rtsp_save_url")
    save_dir = IMAGES_DIR
    interval = st.number_input("저장 주기(초)", min_value=1, max_value=60, value=5, step=1)
    if st.button("RTSP 영상 저장 시작"):
        if rtsp_url_input:
            rtsp_saver.start(rtsp_url_input, save_dir, interval)
            st.success("RTSP 영상 저장을 시작했습니다.")
        else:
            st.error("RTSP 주소를 입력하세요.")
    if st.button("RTSP 영상 저장 중지"):
        rtsp_saver.stop()
        st.info("RTSP 영상 저장을 중지했습니다.")

    # 데이터 소스 선택
    source_type = st.sidebar.selectbox("데이터 소스 선택", DATA_SOURCES)
    images = []
    if source_type == "이미지 폴더":
        image_list = load_image_list()
        if not image_list:
            st.warning("이미지 폴더에 이미지가 없습니다.")
            return
        images = [Image.open(os.path.join(IMAGES_DIR, img)) for img in image_list]
        image_names = image_list
    elif source_type == "비디오 파일":
        video_file = st.sidebar.file_uploader("비디오 파일 업로드", type=["mp4", "avi", "mov"])
        if video_file:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(video_file.read())
                frames = get_video_frames(tmp.name, max_frames=30)
                images = frames
                image_names = [f"frame_{i}" for i in range(len(frames))]
        else:
            st.info("비디오 파일을 업로드하세요.")
            return
    else:
        st.warning("지원하지 않는 데이터 소스입니다.")
        return

    # 이미지 선택 (RTSP/비디오의 경우 프레임 넘기기)
    if len(images) > 1:
        st.markdown("#### 프레임 탐색")
        frame_idx = st.slider("프레임 선택", 0, len(images)-1, 0)
        image = images[frame_idx]
        image_name = image_names[frame_idx]
    else:
        image = images[0]
        image_name = image_names[0]

    # 버전 선택 및 생성
    versions = get_versions()
    version = st.selectbox("라벨 버전 선택", versions + ["새 버전 생성"])
    if version == "새 버전 생성":
        if st.button("버전 생성"):
            version = create_new_version()
            st.success(f"새 버전 생성: {version}")
            st.experimental_rerun()
        return

    # 라벨 불러오기
    if "labels" not in st.session_state:
        st.session_state.labels = {}
    if (image_name, version) not in st.session_state.labels:
        st.session_state.labels[(image_name, version)] = load_labels(image_name, version)

    boxes = st.session_state.labels[(image_name, version)]

    # 이미지 원본 크기로 표시
    # 이미지 크기 확대 (예: 800px 너비 기준으로 리사이즈)
    DISPLAY_WIDTH = 800
    if image.width < DISPLAY_WIDTH:
        ratio = DISPLAY_WIDTH / image.width
        new_size = (DISPLAY_WIDTH, int(image.height * ratio))
        image_resized = image.resize(new_size)
    else:
        image_resized = image
    st.image(image_resized, caption=image_name, use_column_width=True)
    st.markdown("#### 마우스로 바운딩 박스 그리기")
    # 이미지 크기에 맞게 캔버스 크기 자동 설정
    canvas_result = st_canvas(
        fill_color="rgba(255, 0, 0, 0.3)",
        stroke_width=2,
        background_image=image_resized,
        update_streamlit=True,
        height=image_resized.height,
        width=image_resized.width,
        drawing_mode="rect",
        key="canvas"
    )

    # 박스 추가: 캔버스에서 새 박스가 그려지면
    new_boxes = []
    if canvas_result.json_data is not None:
        for obj in canvas_result.json_data["objects"]:
            if obj["type"] == "rect":
                left = obj["left"]
                top = obj["top"]
                width = obj["width"]
                height = obj["height"]
                x1, y1, x2, y2 = left, top, left + width, top + height
                # 기존 박스와 매칭(좌표가 거의 같으면 기존 박스의 클래스 유지)
                matched = None
                for b in boxes:
                    bx1, by1, bx2, by2 = b["bbox"]
                    if abs(bx1-x1)<5 and abs(by1-y1)<5 and abs(bx2-x2)<5 and abs(by2-y2)<5:
                        matched = b
                        break
                new_boxes.append({
                    "bbox": [x1, y1, x2, y2],
                    "class": matched["class"] if matched else CLASSES[0]
                })
        # 박스 변경 시 업데이트
        if new_boxes != boxes:
            st.session_state.labels[(image_name, version)] = new_boxes
            boxes = new_boxes

    st.markdown("#### 박스별 클래스 지정/수정/삭제")
    if boxes:
        highlight_idx = st.session_state.get("highlight_idx", None)
        for i, box in enumerate(boxes):
            col1, col2, col3, col4 = st.columns([2,2,1,1])
            with col1:
                if st.button(f"선택 {i+1}"):
                    st.session_state["highlight_idx"] = i
                    st.experimental_rerun()
                st.write(f"Box {i+1}: {box['bbox']}")
            with col2:
                new_class = st.selectbox(f"클래스 선택 {i+1}", CLASSES, index=CLASSES.index(box["class"]) if box["class"] in CLASSES else 0, key=f"class_{i}")
                box["class"] = new_class
            with col3:
                if st.button(f"삭제 {i+1}"):
                    boxes.pop(i)
                    st.session_state.labels[(image_name, version)] = boxes
                    st.session_state["highlight_idx"] = None
                    st.experimental_rerun()
            with col4:
                st.write("")
        st.image(draw_boxes(image, boxes, highlight_idx=st.session_state.get("highlight_idx", None)), caption="라벨 미리보기", use_column_width=True)
    else:
        st.info("박스를 그려주세요.")

    # 라벨 저장 (COCO+YOLO 동시 저장)
    if st.button("라벨 저장"):
        save_labels_dual(image_name, boxes, version, IMAGES_DIR, CLASS_MAP)
        st.success(f"라벨 저장 완료! (버전: {version}) COCO/YOLO 포맷 동시 저장됨.")

    st.markdown("#### 클래스별 라벨 분포")
    dist = get_label_distribution(version)
    if dist:
        st.bar_chart(dist)
    else:
        st.info("해당 버전에 라벨링된 데이터가 없습니다.")

    # 누적 라벨링 데이터 임계값 체크 및 학습 연계
    LABEL_THRESHOLD = 500
    total_labels = get_total_label_count()
    st.markdown(f"#### 전체 라벨링 박스 수: {total_labels}")
    if total_labels >= LABEL_THRESHOLD:
        st.success(f"라벨링 데이터가 {LABEL_THRESHOLD}개를 넘었습니다. 모델 학습을 시작할 수 있습니다.")
        st.markdown("##### 모델 학습 파라미터 설정")
        public_dataset = st.selectbox("공개 데이터셋 선택", ["COCO", "Objects365", "OpenImages"])
        user_ratio = st.slider("사용자 데이터 비율", 0.1, 0.9, 0.5, 0.05)
        yolo_version_dir = os.path.join("labels_yolo", version)
        if st.button("YOLO 모델 학습 시작"):
            import requests
            params = {
                "version": version,
                "public_dataset": public_dataset,
                "user_ratio": user_ratio,
                "params": {"yolo_labels_dir": yolo_version_dir, "class_map": CLASS_MAP}
            }
            try:
                resp = requests.post("http://localhost:8000/train", json=params)
                if resp.status_code == 200:
                    st.success(f"YOLO 학습 작업이 제출되었습니다. Job ID: {resp.json().get('job_id')}")
                else:
                    st.error(f"학습 작업 제출 실패: {resp.text}")
            except Exception as e:
                st.error(f"API 연결 오류: {e}")
    else:
        st.info(f"라벨링 데이터가 {LABEL_THRESHOLD}개 미만입니다. ({total_labels}개)")

    st.markdown("#### 모델 버전 관리 및 성능 비교")
    model_versions = get_model_versions()
    model_a = st.selectbox("비교 모델 1 선택", model_versions, key="model_a_compare_1")
    model_b = st.selectbox("비교 모델 2 선택", model_versions, key="model_b_compare")
    test_image = image
    if st.button("두 모델로 테스트 및 비교"):
        # TODO: 실제 모델 로드 및 추론 코드
        boxes_a, scores_a = [], []  # predict_with_model(model_a, test_image)
        boxes_b, scores_b = [], []  # predict_with_model(model_b, test_image)
        st.markdown("##### 모델 1 결과")
        st.image(draw_boxes_with_scores(test_image, boxes_a, scores_a, color="red"), caption=f"{model_a} 결과", use_column_width=True)
        st.markdown("##### 모델 2 결과")
        st.image(draw_boxes_with_scores(test_image, boxes_b, scores_b, color="blue"), caption=f"{model_b} 결과", use_column_width=True)
        # TODO: 성능 지표(정량적 비교)도 함께 표출

    st.markdown("#### 허깅페이스 YOLO 모델 선택 및 추가학습")
    hf_yolo_models = get_yolo_models()
    selected_hf_model = st.selectbox("허깅페이스 YOLO 모델 선택", hf_yolo_models)
    # ...기존 라벨링/학습 연계 코드...
    if st.button("허깅페이스 YOLO 모델로 학습 시작"):
        import requests
        params = {
            "version": version,
            "public_dataset": public_dataset,
            "user_ratio": user_ratio,
            "params": {"hf_model": selected_hf_model, "yolo_labels_dir": yolo_version_dir, "class_map": CLASS_MAP}
        }
        try:
            resp = requests.post("http://localhost:8000/train", json=params)
            if resp.status_code == 200:
                st.success(f"허깅페이스 YOLO 학습 작업이 제출되었습니다. Job ID: {resp.json().get('job_id')}")
            else:
                st.error(f"학습 작업 제출 실패: {resp.text}")
        except Exception as e:
            st.error(f"API 연결 오류: {e}")

    # YOLO 모델 학습 시작 버튼 및 API 호출
    import requests
    st.markdown("---")
    st.markdown("### YOLO 모델 학습")
    if st.button("YOLO 모델 학습 시작"):
        try:
            response = requests.post(
                "http://localhost:8000/train",
                json={
                    "version": version,
                    "public_dataset": "public_data_path",  # 필요시 실제 경로로 수정
                    "user_ratio": 0.5,
                    "params": {
                        "yolo_labels_dir": f"labels/{version}",
                        "class_map": CLASS_MAP
                    }
                }
            )
            st.success(f"학습 요청 완료: {response.json()}")
        except Exception as e:
            st.error(f"학습 요청 실패: {e}")
