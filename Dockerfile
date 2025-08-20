# FROM python -> 도커허브에 이미지를 가져다가 쓰겠다
FROM python:3.10-slim 

# 작업할 디렉토리
WORKDIR /app

#이미지 안으로 내 로컬 파일을 복사
COPY requirements.txt .

# requirements.txt 파일에 명시된 패키지 설치
RUN pip install -r requirements.txt
# 동작을 안하는 경우가 있어서 따로 추가
RUN pip install uvicorn fastapi
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 


# 로컬의 infermain.py 파일을 이미지 안으로 복사
COPY infermain.py .


# 로컬의 model 디렉토리를 이미지 안으로 복사
COPY model/ /app/model/

# 로컬의 imgdata 디렉토리를 이미지 안으로 복사
COPY imgdata/ /app/imgdata/

# 포트번호 설정
# 컨테이너가 7070 포트를 사용한다는 것을 명시
EXPOSE 7070

# 커멘트창에서 명령 내리는 것과 동일
CMD ["uvicorn", "infermain:app", "--host", "0.0.0.0","--port", "7070"]



