# Phân tích và dự đoán khả năng sống sót trên tàu Titanic

Bài tập nhóm của Nguyễn Trần Phi Anh, Võ Minh Tiến và Nguyễn Trương Cao Sơn. Dự án dùng dữ liệu hành khách để khảo sát mối liên hệ giữa đặc điểm hành khách và nhãn sống sót (`Survived`), sau đó thử nghiệm mô hình Random Forest.

## Theo dõi quy trình

1. [Notebook tiền xử lý](code/titanic_preprocessing.ipynb) làm sạch và chuẩn bị bảng hành khách.
2. [Notebook huấn luyện](RandomForest/code/train_model.ipynb) và [các hàm hỗ trợ](RandomForest/code/utils.py) nằm trong nhánh thực nghiệm Random Forest. [Thư mục dữ liệu](RandomForest/data/) có tập huấn luyện và tập kiểm thử.
3. [Thư mục kết quả](RandomForest/result/) lưu kết quả tìm kiếm cấu hình và các mô hình đã huấn luyện. [submission.csv](submission.csv) chứa kết quả dự đoán theo định dạng bài thi.

Nguồn dữ liệu và định nghĩa các cột nằm tại [Titanic – Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/data).
