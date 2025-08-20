from fastapi import FastAPI

app = FastAPI()

@app.get('/') # http://127.0.0.1/ 끝에 /가 붙으니 요청
def read_root():
    return {'result':'카리나', 'score':'0.98'} # 요청한 클라이언트에게 리턴 데이터를 전달 -> JSON 형태로 보내야함.

@app.get('/image') 
def make_image():
    return {'result': '생성완료'}

@app.get('/chatbot')
def make_chatbot():
    return {'result': '안녕하세요 저는 chatGPT입니다'}
