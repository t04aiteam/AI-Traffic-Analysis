# Bộ cập nhật traffic-ai tại site

Thư mục này cập nhật API traffic-ai trên máy chủ không có internet, ngay trong container
Docker đang chạy nó. Chỉ thay mã Python (và một file cấu hình nhỏ); image, trọng số mô hình,
volume và tham số chạy giữ nguyên. Mỗi bước đều tự kiểm tra, và nếu cập nhật lỗi thì tự
khôi phục mã cũ.

File `VERSION` ghi bản build này.

## 1. Đưa thư mục lên máy chủ

Máy chủ chỉ cần Docker và các lệnh shell cơ bản. Không cần unzip, tar, python hay
sha256sum: Docker và container API tự giải nén và kiểm tra file. Đừng nén thư mục; chép
nguyên thư mục.

Chép nguyên thư mục, không sửa gì: Drive → USB → máy Windows. Sau đó, trong PowerShell
trên máy đó:

```powershell
scp -r .\traffic-ai-site-XXXX <user>@<server>:~/
```

## 2. Trên máy chủ

```bash
cd ~/traffic-ai-site-XXXX
bash site.sh check      # chỉ đọc. Phải kết thúc bằng ">>> READY"
bash site.sh apply      # khoảng 1-3 phút. Phải kết thúc bằng ">>> DONE"
bash site.sh probe      # tùy chọn, ~2 phút: báo cáo bộ nhớ GPU trong reports/
```

`apply` và `rollback` vẫn tiếp tục chạy nền nếu mất kết nối SSH; chỉ cần kết nối lại và chạy
`bash site.sh status`. Nếu `apply` bị ngắt giữa chừng (mất điện, bị kill), chạy lại
`bash site.sh apply`: nó khôi phục mã cũ trước, rồi cài lại từ đầu.

Vậy là xong. Nếu `apply` lỗi ở bước nào, nó báo rõ và tự khôi phục mã cũ
(`>>> ROLLED BACK`). API vẫn chạy bản cũ, không cần làm gì thêm tại site.

Muốn quay lại bản cũ sau khi đã cập nhật thành công:

```bash
bash site.sh rollback
```

## 3. Mang về

Thư mục `logs/`, và `reports/` nếu đã chạy probe. Đều là file văn bản nhỏ.

## Nếu thấy thông báo...

| Thông báo | Cách xử lý |
|---|---|
| `docker needs root here` | `sudo bash site.sh check` (apply cũng dùng `sudo`) |
| `kit files are damaged` | Chép lại thư mục từ USB |
| `API container not found` | API không chạy bằng container Docker ở cổng 7862. Mang `logs/` về; đừng tự xoay xở |
| `several containers publish 7862` | `CONTAINER=<tên> bash site.sh check`, lấy đúng tên trong danh sách nó in ra |
| `new code fails to import` | Image thiếu thư viện bản này cần. Chưa có gì bị thay đổi; mang `logs/` về |
| `$'\r': command not found` | File bị đổi sang xuống dòng kiểu Windows: `sed -i 's/\r$//' site.sh` |
| `API container not found` + phần khảo sát | API không chạy bằng container Docker ở đây. Phần khảo sát cho biết nó chạy thế nào (tiến trình, thư mục, lệnh khởi động); mang `logs/` về |
| `[NOTE] no restart policy` | Sau khi khởi động lại máy, API không tự chạy trừ khi có script khởi động. Ổn nếu máy có script đó |
| `started with --rm` | `apply` từ chối: Docker sẽ xóa container (và bản cập nhật) khi nó dừng |
| `ROLLBACK DID NOT COME BACK HEALTHY` | `bash site.sh rollback`, rồi `docker logs --tail 100 <container>`; mang cả hai về |

## Cần biết

- Bản cập nhật nằm trong container. `docker restart` hay khởi động lại máy vẫn giữ nó,
  nhưng tạo lại container từ image (`docker rm` + `docker run`, hoặc `docker compose up`
  sau khi đổi compose) sẽ trả về mã cũ. Khi đó chỉ cần chạy lại `bash site.sh apply`.
- Cấu hình nằm trong `runtime.env` cạnh `main.py` (mô hình tự giải phóng sau 60 giây không
  dùng). Biến môi trường đặt trực tiếp trên container luôn được ưu tiên hơn file này.
- Bản sao lưu mã cũ nằm trong `backups/`, mỗi lần apply một thư mục.
