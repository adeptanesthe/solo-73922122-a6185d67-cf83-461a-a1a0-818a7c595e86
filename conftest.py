# 空的根 conftest: 让裸 `pytest` 调用也把项目根加入 sys.path,
# 从而可以 import app.* (等价于在项目根执行 `python -m pytest`)。
