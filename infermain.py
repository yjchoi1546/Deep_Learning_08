from fastapi import FastAPI, UploadFile, File, Request, HTTPException, Query
from pydantic import BaseModel # 데이터 예외처리시 사용
from typing import List # 타입 체크시 사용
from PIL import Image # 이미지 처리시 사용
import torch  # 모델 사용시 사용
import torch.nn as nn
import torchvision.transforms as transforms  # 이미지 처리시 사용
import torchvision.models as models # 모델 사용시 사용
import json





app = FastAPI(title="ResNet34 Inferance")

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = models.resnet34(pretrained=True)
model.fc = nn.Linear(in_features=512, out_features=3, bias=True) #원래 아웃풋 피처가 1000인데 3으로 바꾸기 위해 다시 사용 # 기존 코드에서 그대로 붙여넣기
model.load_state_dict(torch.load('./model/mymodel2.pth')) 
model.eval() # 추론모델 함수 기능 정지
model.to(device) # 모델을 gpu에 올려야 함
# 모델을 디바이스에 올려야 함

# 전처리 Test된 거 가져옴
transforms_infer = transforms.Compose(
    [# 원래는 사람의 얼굴만 잘라오는 라이브러리를 사용함 이렇게 가로세로 다른 이미지를 224로 통일하면 깨짐
        transforms.Resize((224,224)), # 이미지넷이 이 규격임 # 이중괄호
        transforms.ToTensor(), # 텐서로 변환
        transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])# 정규화
    ]
)
# 이미지 전처리 코드 그대로 붙여넣기

# 상대방에게 전달할시 데이터 타입 정의
class response(BaseModel):#response_model=response 응답시 타입 정의
    name: str
    score : float
    type : int

@app.post("/predict", response_model=response) # post 메소드 사용 -> postman 에서 get이 아닌 post 로 해야함
# post는 서버에서 정보를 저장하기 위해서 사용(보안성도 높음). get은 조회 전용.
async def predict(file: UploadFile=File(...)): # -> 여기서 파일 넣는 곳을 더 만들고 싶으면 file1: / file2
    # async : 비동기식 -> 여러 사람이 대기 없이 동시에 서버 접속 (보통 await랑 같이 사용)
    # endpoint로 들어올때 파일 필요, file: 은 키값 수정해서 이 타입으로 , 
    # UploadFile = File(...) 은 fastapi가 정해놓은 형태(고정)
    # 이미지 2개 보낼때를 가정
    image = Image.open(file.file) # 이미지 불러옴
    image.save('./imgdata/test.jpg') #실제로는 test를 uuid4(file이름이 test로 저장되면 큰일나니까 무작위로 생성하여 넣음), 카운트, timestamp로 저장
    img_tensor = transforms_infer(image).unsqueeze(0).to(device) #[3,224,224] # 이미지 전처리
    # unsqueeze(0) 삼차원을 [1,3,224,224]으로 배치 추가 위해 차원 추가
    # to(device) 이미지를 디바이스에 올려야 함


    with torch.no_grad(): # 기울기 값 계산 끄기
        pred = model(img_tensor)
        print('예측값: ',pred)

    pred_result = torch.max(pred,dim=1)[1].item() #0,1,2 중 하나가 나옴 # 최대값 인덱스 추출 # [1]은 모델이 예측한 클래스 인덱스 값
    score = nn.Softmax()(pred)[0] #활성화 함수 -> 다중 클래스 분류모델에서 사용 # 예측값 텐서에 소프트 맥스를 적용 #[0] -> 모델이 예측값 (ex. 0.67 , 0.88 이런식)
    print("Softmax: ",score)
    classname = ['마동석','카리나','키스오브라이프 하늘'] # 0,1,2 순서대로 적어놓음
    name = classname[pred_result] # 실제 정답 값
    print('name :',name)

    return response(name=name, score=float(score[pred_result]),type=pred_result) #score가 float 인줄 알았는데, list 였음. 그래서 float 값으로 변형해준것

# 더미데이터를 꼭 보내줘야함.(같이 작업할 때) -> 어떤 데이터로 도착하는 지 확인하기 위해서.
@app.post("/predict",response_model=response)
async def predict(file: UploadFile=File(...)):
    return response(name='test1', score=0.123, type=1) # 반드시 더미 데이터로




