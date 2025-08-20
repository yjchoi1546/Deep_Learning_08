from fastapi import FastAPI

app = FastAPI()

@app.get('/')
def yoonjaemodel():
    return {'model':'yoonjae'}