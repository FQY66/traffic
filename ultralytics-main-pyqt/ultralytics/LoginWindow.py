

from PyQt5.QtWidgets import QMainWindow, QMessageBox
from PyQt5.QtCore import Qt, pyqtSignal
from main_win.login import Ui_MainWindow as Ui_LoginWindow
import pymysql
# from passlib.hash import bcrypt as bc  # 用于密码加密验证

import bcrypt

class LoginWindow(QMainWindow):
    login_success = pyqtSignal(str)  # 登录成功信号，携带用户名

    def __init__(self):
        super().__init__()
        self.ui = Ui_LoginWindow()
        self.ui.setupUi(self)
        self.setWindowTitle("用户登录")

        # 数据库连接
        self.db = None
        self.connect_to_database()

        # 界面初始化
        self.ui.widget_2.show()  # 默认显示登录界面
        self.ui.widget_3.hide()  # 隐藏注册界面

        # 按钮连接
        self.ui.pushButton.clicked.connect(self.show_login_widget)
        self.ui.pushButton_2.clicked.connect(self.show_register_widget)
        self.ui.pushButton_3.clicked.connect(self.login)
        self.ui.pushButton_5.clicked.connect(self.register)

        # 无边框窗口移动支持
        self.m_flag = False
        self.m_Position = None

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.m_flag = True
            self.m_Position = event.globalPos() - self.pos()  # 获取鼠标相对窗口的位置
            event.accept()

    def mouseMoveEvent(self, event):
        if Qt.LeftButton and self.m_flag:
            self.move(event.globalPos() - self.m_Position)  # 移动窗口
            event.accept()

    def mouseReleaseEvent(self, event):
        self.m_flag = False
        event.accept()

    def connect_to_database(self):
        try:
            self.db = pymysql.connect(
                host="localhost",
                user="root",
                password="123456",
                port=3307,
                database="db_traffic",
                charset="utf8mb4",
                cursorclass=pymysql.cursors.DictCursor
            )
        except Exception as e:
            QMessageBox.critical(self, "数据库错误", f"无法连接到数据库: {str(e)}")
            self.db = None

    def show_login_widget(self):
        self.ui.widget_2.show()
        self.ui.widget_3.hide()

    def show_register_widget(self):
        self.ui.widget_2.hide()
        self.ui.widget_3.show()

    def login(self):
        if self.db is None:
            self.connect_to_database()
            if self.db is None:
                return

        username = self.ui.lineEdit.text().strip()
        password = self.ui.lineEdit_2.text().strip()

        if not username or not password:
            QMessageBox.warning(self, "登录失败", "请输入用户名和密码")
            return

        try:
            with self.db.cursor() as cursor:
                sql = "SELECT id, username, password FROM usr WHERE username = %s AND is_deleted = 0"
                cursor.execute(sql, (username,))
                user = cursor.fetchone()
                if user:
                    hashed_password_bytes = user['password'].encode('utf-8')

                    if bcrypt.checkpw(password.encode('utf-8'), hashed_password_bytes):
                    # if user and bcrypt.checkpw(password, user['password']):
                        self.login_success.emit(username)  # 发送登录成功信号
                        self.hide()  # 隐藏登录窗口
                    else:
                        QMessageBox.warning(self, "登录失败", "用户名或密码错误")
                else:
                    QMessageBox.warning(self, "登录失败", "用户名或密码错误")
        except Exception as e:
            print(e)
            QMessageBox.critical(self, "数据库错误", f"登录过程中发生错误: {str(e)}")


    def register(self):
        if self.db is None:
            self.connect_to_database()
            if self.db is None:
                return

        username = self.ui.lineEdit_3.text().strip()
        password = self.ui.lineEdit_4.text().strip()
        confirm_password = self.ui.lineEdit_5.text().strip()

        if not username or not password:
            QMessageBox.warning(self, "注册失败", "请输入用户名和密码")
            return

        if password != confirm_password:
            QMessageBox.warning(self, "注册失败", "两次输入的密码不一致")
            return

        if len(password) < 6:
            QMessageBox.warning(self, "注册失败", "密码长度至少为6位")
            return

        try:
            with self.db.cursor() as cursor:
                # 检查用户名是否已存在
                sql = "SELECT id FROM usr WHERE username = %s"
                cursor.execute(sql, (username,))
                if cursor.fetchone():
                    QMessageBox.warning(self, "注册失败", "用户名已存在")
                    return

                # 加密密码
                # hashed_password = bcrypt.hash(password)
                hashed_password = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())

                # 插入新用户
                sql = "INSERT INTO usr (username, password) VALUES (%s, %s)"
                cursor.execute(sql, (username, hashed_password))
                self.db.commit()

                QMessageBox.information(self, "注册成功", "注册成功，请登录")
                self.show_login_widget()  # 切换到登录界面
        except Exception as e:
            self.db.rollback()
            QMessageBox.critical(self, "数据库错误", f"注册过程中发生错误: {str(e)}")