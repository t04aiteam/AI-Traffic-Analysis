# Bộ cập nhật traffic-ai tại site

Thư mục này cập nhật API traffic-ai trên máy chủ không có internet. Nó xem API đang chạy thế
nào, cho biết có thể làm gì, đề xuất một lựa chọn, rồi làm theo lựa chọn của bạn. Chỉ thay
mã Python (và một file cấu hình nhỏ); trọng số mô hình và cách khởi động API giữ nguyên. Mỗi
bước đều tự kiểm tra, và nếu cập nhật lỗi thì tự khôi phục mã cũ.

Nó xử lý được hai kiểu:

- **Container Docker** (tìm theo cổng publish, 7862): chép mã vào container đang chạy rồi
  khởi động lại container.
- **Chương trình chạy trực tiếp** trên máy chủ (tìm theo cổng nó lắng nghe): thay file tại
  chỗ rồi khởi động lại với đúng lệnh, thư mục, user và biến môi trường cũ.

File `VERSION` ghi bản build này.

## 1. Đưa thư mục lên máy chủ

Máy chủ chỉ cần các lệnh shell cơ bản (và Docker, nếu API chạy bằng Docker). Không cần
unzip, tar, python hay sha256sum: python của chính API tự giải nén và kiểm tra file. Đừng
nén thư mục; chép nguyên thư mục.

Chép nguyên thư mục, không sửa gì: Drive → USB → máy Windows. Sau đó, trong PowerShell
trên máy đó:

```powershell
scp -r .\traffic-ai-site-XXXX <user>@<server>:~/
```

## 2. Trên máy chủ

```bash
cd ~/traffic-ai-site-XXXX
bash site.sh
```

Nó in ra những gì tìm thấy, rồi các lựa chọn đánh số, ví dụ:

```
== Options
  1) Update to 4419cc8: ..., and make Docker start it again after a reboot   <- recommended
  2) Update to 4419cc8: ... only (after a reboot it stays down unless something else starts it)
  3) Do nothing now

>>> RECOMMENDED: 1, because ...
Type a number and press Enter (Enter alone = 1, q = quit):
```

Nhấn Enter để chọn phương án được đề xuất, gõ số khác, hoặc `q` để thoát. Chưa có gì thay
đổi trước khi bạn trả lời. Cập nhật mất khoảng 1-3 phút và phải kết thúc bằng `>>> DONE`.

Khi không có lựa chọn nào an toàn, nó báo `>>> NO SAFE OPTION` hoặc
`>>> NO OPTION I CAN RECOMMEND` kèm lý do. Khi đó chọn "Do nothing", mang `logs/` về và hỏi
Claude. Nếu lý do kết thúc bằng "Re-run with sudo ..." hoặc "Re-run as that user ...", chạy
đúng lệnh đó.

Sau khi cập nhật, chạy `bash site.sh probe` khi không có yêu cầu khác trong hai chu kỳ chờ.
Kiểm tra `verified` trong `reports/`. Nếu Docker ẩn PID, đối chiếu `docker top` và
`nvidia-smi` trên máy chủ khi xử lý và sau 60 giây nghỉ. Mục tiêu là 0 MiB cho cả API và tiến trình con.

Cập nhật vẫn chạy nền nếu mất kết nối SSH; chỉ cần kết nối lại và chạy `bash site.sh status`.
Nó báo `>>> WAIT` khi cập nhật còn đang chạy, và `>>> NOT FINISHED` kèm lệnh cần chạy khi cập nhật hoặc rollback bị
ngắt giữa chừng. Mã thoát 0 và `[ OK ] health` nghĩa là không có cập nhật nào đang chạy hay dở dang.

Muốn quay lại bản cũ sau khi đã cập nhật thành công: chạy `bash site.sh` và chọn "Roll back",
hoặc `bash site.sh rollback`.

Nếu API đang tắt (ví dụ sau khi khởi động lại máy), chạy `bash site.sh start`, rồi chạy lại `bash site.sh`.
`start` dùng bản ghi lệnh chạy mới nhất: của kit này, của kit trước trong thư mục home, hoặc của phần tự khởi
động. Không có bản ghi thì nó tìm thư mục API và chạy `.venv/bin/python3 main.py` ở đó. Nếu thấy nhiều thư mục,
nó in ra một lệnh cho mỗi thư mục.

Nếu API đang chạy mà `/health` không trả lời, `RESTART=1 bash site.sh start` dừng nó và chạy lại đúng code đó.

Lệnh khác: `bash site.sh check` (cùng phần tìm thấy và lựa chọn, không hỏi), `status`, `start`, `apply`,
`rollback`, `probe`, và `boot` (chỉ bước tự khởi động, không cập nhật:
`BOOT_HOW=systemd bash site.sh boot`, hoặc `BOOT_HOW=cron`).

## 3. Mang về

Thư mục `logs/`, và `reports/` nếu đã chạy probe. Đều là file văn bản nhỏ. Mật khẩu và khóa
trong dòng lệnh được che (`***`) trước khi ghi.

## Nếu thấy thông báo...

| Thông báo | Cách xử lý |
|---|---|
| `docker needs root here` / `Re-run with sudo` | Chạy đúng lệnh nó in ra (`sudo bash site.sh`) |
| `Re-run as that user` | Chạy đúng lệnh nó in ra (`sudo -u <user> bash site.sh`) |
| `kit files are damaged` | Chép lại thư mục từ USB |
| `the API was not found on port 7862` | Nếu API dùng cổng khác: `PORT=<cổng> bash site.sh`. Nếu không, mang `logs/` về và hỏi Claude |
| `several containers publish 7862` | `CONTAINER=<tên> bash site.sh`, lấy đúng tên trong danh sách nó in ra |
| `its folder ... belongs to someone else` | API chạy bằng một user nhưng thư mục thuộc user khác. Chưa có gì thay đổi; hỏi Claude |
| `links or not writable by you` | Có file cập nhật cần ghi nhưng không ghi được. Chưa có gì thay đổi; hỏi Claude |
| `new code fails to import` | Máy chủ thiếu thư viện bản này cần. Chưa có gì thay đổi; mang `logs/` về |
| `>>> GPU PACKAGE NOT INSTALLED` | API đang chạy và code đã cập nhật; ONNX Runtime giữ nguyên như trước, biển số đọc trên CPU. Lý do ở cùng dòng đó. Nếu là `the GPU is busy now` thì chạy lại `bash site.sh` sau. Nếu không, mang `logs/` về |
| `>>> GPU PACKAGE INSTALLED, BUT NOT SEEN ON THE GPU` | Gói đã cài nhưng lần đọc thử không chạy trên GPU. API vẫn đọc được biển số. Mang `logs/` về |
| `>>> STOPPED: the API is not running` | API đang tắt. Chạy lệnh đầu tiên nó in ra: `start` khởi động lại code đang cài, `apply` làm nốt lần cập nhật bị ngắt. `rollback` trả lại code và gói cũ rồi khởi động |
| `>>> WAIT: the API is starting` | Chương trình đang chạy nhưng chưa mở cổng. Một phút sau chạy lại đúng lệnh đó |
| `>>> NOT TESTED WITH AN IMAGE` | GPU bận suốt 5 phút, hoặc hết bộ nhớ ba lần liên tiếp, nên chưa đọc thử được biển số. Bản cập nhật vẫn giữ và API trả lời `/health`. Sau đó chạy `bash site.sh apply`: nó chỉ đọc thử lại |
| `>>> TEST FAILED` | Lần `apply` sau đọc thử lại và code đang cài không đọc được biển số. API vẫn trả lời `/health`. Mang `logs/` về; `bash site.sh rollback` trả lại code cũ |
| `>>> NOT DONE` / `API does not answer /health` | Code đã cài nhưng API đang không trả lời. Làm theo các dòng bên dưới, đúng thứ tự: chờ, khởi động lại, rollback |
| `>>> NOT FINISHED` | Cập nhật hoặc rollback bị ngắt giữa chừng. Chạy đúng lệnh nó in ra, kể cả khi `/health` OK |
| `>>> START AT BOOT IS NOT SET UP:` | Bản cập nhật vẫn tốt: đừng rollback. Chỉ thiếu phần tự khởi động sau khi khởi động lại máy, lý do ở cùng dòng. Chạy một trong các lệnh nó in ra |
| `the GPU lock file ... belongs to ...` | Code mới sẽ không nạp được mô hình. Chưa có gì thay đổi. Chạy lệnh `sudo` nó in ra rồi chạy lại kit |
| `this kit's folder belongs to root` / `you cannot write to ...` | Root đã chép hoặc giải nén kit. Chạy lệnh `cp` nó in ra: nó chạy tiếp từ bản chép. Chưa có gì thay đổi |
| `the apply did not begin` | Phần chạy nền kết thúc trước dòng đầu tiên. Chưa có gì thay đổi; mang `logs/` về |
| `no disk space left in ...` | Giải phóng ổ đĩa chứa kit. Nếu nó báo không ghi được kết quả, chạy `bash site.sh check` để xem đang cài bản nào |
| `This step HAD changed the API` | Nó dừng sau khi đã bắt đầu ghi. Nếu dòng ngay trên có ghi lệnh thì chạy lệnh đó. Nếu không, chạy `bash site.sh status`. Có `[ OK ] health` và không còn việc dở dang thì đừng rollback. Nếu không có, chạy `bash site.sh rollback`. Sau đó mang `logs/` về và hỏi Claude |
| `>>> START AT BOOT IS NOT SET UP YET` | Đã cập nhật xong, nhưng SSH bị ngắt trước bước cuối. Chạy đúng lệnh nó in ra |
| `keeps no file permissions` | Kit đang chạy từ USB hoặc ổ chia sẻ. Chạy lệnh `cp` nó in ra rồi chạy kit từ thư mục mới. Chưa có gì thay đổi |
| `Run it without sudo` | Chương trình chạy trực tiếp được cập nhật bằng chính user của nó. Chạy đúng lệnh nó in ra. Chưa có gì thay đổi |
| `runs as user ..., and this kit belongs to ...` | Chép kit vào thư mục home của user chạy API rồi chạy bằng user đó. Chưa có gì thay đổi |
| `... is a link, and root must not write through it` | Xóa link đó trong thư mục kit rồi chạy lại. Chưa có gì thay đổi |
| `its files are not the same as before the update` | API đã chạy lại, nhưng gói cũ bị ai đó sửa trong lúc chờ. Mang `logs/` về và hỏi Claude |
| `fast-plate-ocr is not installed` / `does not import` | Thiếu nó thì không bản nào đọc được biển số. Chưa thay đổi gì; hỏi Claude |
| `started with --rm` | Docker xóa container đó khi nó dừng, nên cập nhật sẽ không giữ được. Hỏi Claude |
| `DEPLOYED_VERSION names this kit's version, but ...` | Có người đã đặt code khác dưới file phiên bản. `apply` cài lại bản này nếu code đó thuộc repo này; nếu không, nó dừng và chưa thay đổi gì |
| `$'\r': command not found` | File bị đổi sang xuống dòng kiểu Windows: `sed -i 's/\r$//' site.sh` |
| `ROLLBACK DID NOT COME BACK HEALTHY` | `bash site.sh rollback`, rồi mang `logs/` về và hỏi Claude |
| `the systemd service did not come up healthy` | Kit đã gỡ service và API chạy như trước. Mang `logs/` về cùng kết quả của `journalctl -u traffic-ai-api -n 100` |
| `could not install ... (sudo refused?)` | Sai mật khẩu, hoặc user của bạn không dùng được sudo. Bản cập nhật vẫn tốt. Chạy lệnh nó in ra: với mật khẩu đúng, hoặc lệnh dùng crontab |
| `already exists and was not written by this kit` | Đã có `traffic-ai-api.service` do người khác tạo. Chưa có gì thay đổi; hỏi Claude |
| `without Restart=always` | API là service chạy bằng user thường và không tự chạy lại. Chưa có gì thay đổi; hỏi Claude |

## Cần biết

- Docker: bản cập nhật nằm trong container. `docker restart` hay khởi động lại máy vẫn giữ
  nó, nhưng tạo lại container từ image (`docker rm` + `docker run`, hoặc `docker compose up`
  sau khi đổi compose) sẽ trả về mã cũ. Khi đó chỉ cần chạy lại `bash site.sh`.
- Chương trình chạy trực tiếp: bộ cập nhật chỉ chạy bằng đúng user đang chạy API, và chỉ khi
  user đó sở hữu thư mục API. Nó không bao giờ dùng quyền root trên file hay chương trình của
  user khác. Nó cho biết có gì khởi động API sau khi khởi động lại máy (dòng crontab
  `@reboot` hoặc service systemd đã được enable). Nếu chưa có gì, nó đề xuất hai cách, tốt nhất trước:
  - **service systemd** `traffic-ai-api.service` (khuyên dùng; hỏi mật khẩu sudo một lần): chạy API
    bằng cùng user, tự khởi động sau khi khởi động lại máy và tự chạy lại khi bị sập. Nếu service
    không chạy ổn, kit gỡ service và chạy lại API như trước.
  - **dòng crontab `@reboot`** (không cần sudo; chỉ khi máy chạy cron): khởi động sau khi khởi động
    lại máy, nhưng không tự chạy lại khi bị sập. Các dòng crontab khác được giữ nguyên.

  Nếu SSH bị ngắt khi đang cập nhật, dòng crontab vẫn được thêm. Service cần mật khẩu sudo nên chưa được cài;
  khi đó `status` và `check` in ra lệnh cần chạy.

  Cả hai lưu lệnh chạy trong `~/.traffic-ai-boot/`, chỉ user đó đọc được. Service đã có nhưng chưa
  enable thì kit đề xuất `sudo systemctl enable`.
  Gỡ service của kit: `sudo systemctl disable --now traffic-ai-api` và
  `sudo rm /etc/systemd/system/traffic-ai-api.service`, rồi tự chạy API bằng tay.
  Log của API vẫn ở file cũ; thông báo của systemd xem bằng `journalctl -u traffic-ai-api`.
- Cấu hình nằm trong `runtime.env` cạnh `main.py` (cần HTTPX). Sau 60 giây nghỉ, tiến trình con
  thoát, giải phóng CUDA và xóa trạng thái theo dõi xe. Yêu cầu tiếp theo sẽ tải lại mô hình. Biến môi trường đặt trực tiếp trên container hay chương trình luôn được ưu tiên hơn
  file này.
- Gói GPU (chỉ khi kit có thư mục `wheels/`): fast-plate-ocr chỉ chạy trên GPU khi ONNX Runtime là bản có
  CUDA. `check` in ra API đang có gì và `apply` sẽ làm gì. `apply` cập nhật code trước, rồi cài gói hợp với
  Python và bản CUDA của torch; không hỏi gì thêm. Gói không chạy được thì gói cũ được trả lại, code mới vẫn
  giữ, và API vẫn chạy. Dòng `>>> GPU PACKAGE ...` ở cuối cho biết kết quả. Không cần pip.
  - Chương trình chạy trực tiếp: gói mới được giải nén vào thư mục `.traffic-ai-onnx-...` trong
    site-packages của API và đọc thử một biển số trên GPU, trong khi API vẫn chạy với gói cũ. Đọc được thì kit mới đổi
    tên thư mục để thay gói và khởi động lại API. Gói cũ nằm lại trong thư mục đó; `rollback` trả lại đúng các file ấy.
  - Docker: root giải nén vào `/.traffic-ai-onnx`, thử import bằng user của API, rồi chuyển vào.
    Tạo lại container sẽ mất cả code lẫn gói, nên hãy chạy lại `bash site.sh`.
  - `uv sync` hay `pip install` chạy sau đó trong môi trường của API có thể gỡ gói này. Chạy lại `bash site.sh`.
    `rollback` vẫn trả lại code trước khi cập nhật, và in ra đó là bản nào.
- Đừng xóa, di chuyển hay đổi tên các thư mục mà kit liệt kê ở cuối (`Do not delete, move or rename`): thư
  mục kit này, gói cũ, và thư mục kit trước nếu API còn ghi log vào đó (nó giữ bản sao lưu của mã cũ hơn).
- GPU dùng chung với audio-api và chi-ban. Trước khi nạp mô hình lên GPU, API lấy file khóa
  `/tmp/tts-gpu0.lock` mà hai dịch vụ kia cũng dùng, rồi kiểm tra GPU còn đủ bộ nhớ trống. Nếu
  không đủ, yêu cầu đó nhận `503` kèm `Retry-After: 30` và không nạp gì. `bash site.sh check` cho
  biết container có thấy file khóa của máy chủ không; nếu không, việc kiểm tra bộ nhớ vẫn chạy
  nhưng có thể nạp cùng lúc với dịch vụ khác. Một lần gọi mô hình bị treo 10 phút
  (`GPU_WORKER_TIMEOUT_SECONDS=600`) sẽ làm tiến trình suy luận bị dừng hẳn, giải phóng bộ nhớ
  GPU; yêu cầu đó nhận `503`, yêu cầu tiếp theo chạy tiến trình mới.
- Bản sao lưu mã cũ (main.py, utils/, tracking/) nằm trong `backups/`, mỗi lần cập nhật một thư mục.
