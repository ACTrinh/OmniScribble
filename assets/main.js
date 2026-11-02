const SERVER_PROCESSED_FOLDERS=(()=>{try{return JSON.parse(document.getElementById('processedFoldersData')?.textContent||'[]')}catch{return []}})();
const UI_TEST=(()=>{try{return JSON.parse(document.getElementById('uiTestData')?.textContent||'null')}catch{return null}})();
const UI_TEST_MODE=!!UI_TEST?.fixture;

/* ════════ English / Vietnamese interface ════════ */
const UI_VI={
  'Language':'Ngôn ngữ','English':'Tiếng Anh',
  'Motion Sketch Studio':'Xưởng hoạt họa bản phác thảo',
  'Create':'Tạo mới','Upload':'Tải lên','Choose a sketch':'Chọn bản phác thảo',
  'Choose a sketch to begin':'Chọn bản phác thảo để bắt đầu',
  'Your selected sketch will appear here.':'Bản phác thảo đã chọn sẽ xuất hiện tại đây.',
  'Sketch':'Bản phác thảo','Caption':'Câu lệnh','Render':'Kết xuất',
  'Selected sketch':'Bản phác thảo đã chọn','Selected caption':'Câu lệnh đã chọn',
  'Suggested motions':'Chuyển động được gợi ý','Or write your own':'Hoặc tự viết mô tả',
  'Describe how the sketch should move':'Mô tả cách bản phác thảo chuyển động',
  'Continue to objects':'Tiếp tục đến đối tượng','Continue':'Tiếp tục',
  'Settings':'Cài đặt','Notifications':'Thông báo',
  'Show status messages while the workflow runs.':'Hiện thông báo trạng thái khi quy trình đang chạy.',
  'AI is working…':'AI đang xử lý…','Rendering…':'Đang kết xuất…',
  'Final animation':'Hoạt ảnh hoàn chỉnh','Workflow stages':'Các giai đoạn xử lý',
  'Workflow mode':'Chế độ xử lý','Previous stage':'Giai đoạn trước','Next stage':'Giai đoạn tiếp theo',
  'AUTO AGENT':'TRỢ LÝ TỰ ĐỘNG','AGENT ANALYSIS':'PHÂN TÍCH CỦA AI',
  'Preparing objects':'Đang chuẩn bị đối tượng','Stroke assignments':'Gán nét vẽ',
  'Stroke IDs':'Mã nét vẽ','Assigning strokes to':'Đang gán nét cho','Done':'Xong',
  'What should AI change?':'Bạn muốn AI sửa gì?',
  'Describe the changes you want':'Mô tả thay đổi bạn mong muốn',
  'Tell AI how to improve the suggestions':'Mô tả cách AI nên cải thiện các gợi ý',
  'Edit manually':'Chỉnh sửa thủ công','Ask AI to revise':'Yêu cầu AI sửa lại',
  'Return to auto & continue':'Quay lại tự động & tiếp tục',
  'Revise trajectory':'Chỉnh sửa quỹ đạo','Tell AI what to change':'Mô tả điều AI cần sửa',
  'Send →':'Gửi →','Enter to send · Shift+Enter for a new line':'Enter để gửi · Shift+Enter để xuống dòng',
  '* Use':'* Dùng',
  'AI Instructions':'Hướng dẫn AI','Save & Render':'Lưu & kết xuất',
  'Create new sketch':'Tạo bản phác thảo mới','Upload existing':'Tải tệp có sẵn',
  'Processed Folders':'Thư mục đã xử lý','Processed datasets':'Dữ liệu đã xử lý',
  'Assigned Sketch':'Bản phác thảo được giao','Scanning…':'Đang quét…',
  'No processed datasets found':'Không tìm thấy dữ liệu đã xử lý',
  'Motion Prompts':'Câu lệnh chuyển động','No prompts yet':'Chưa có câu lệnh',
  'Motion Prompt':'Mô tả chuyển động','AI Ready':'AI đã sẵn sàng',
  'Decomp':'Phân rã',
  'Describe the motion — e.g. "A butterfly flaps its wings approaching a flower"':'Mô tả chuyển động — ví dụ: "Một con bướm vỗ cánh bay đến gần bông hoa"',
  'Draw':'Vẽ','Prompt':'Gợi ý','Segment':'Phân đoạn','Trajectory':'Quỹ đạo','Animate':'Tạo hoạt ảnh',
  'Pen':'Bút','Erase':'Tẩy','Clear':'Xóa','Size':'Kích thước',
  'CLIPasso strokes:':'Số nét CLIPasso:','Convert to SVG':'Chuyển sang SVG',
  'Convert your drawing to SVG using CLIPasso':'Chuyển bản vẽ sang SVG bằng CLIPasso',
  'This may take a few minutes.':'Quá trình này có thể mất vài phút.',
  'Objects':'Đối tượng','Object':'Đối tượng','Strokes':'Nét vẽ','Segmentation':'Phân đoạn',
  'butterfly, flower, tree':'bướm, hoa, cây','Grounded-SAM output preview':'Bản xem trước kết quả Grounded-SAM',
  'Grounded-DINO + SAM output preview':'Bản xem trước kết quả Grounded-DINO + SAM',
  'New object':'Đối tượng mới','Object name':'Tên đối tượng','Object Name':'Tên đối tượng',
  'Object name.':'Tên đối tượng.','Object label not found':'Không tìm thấy nhãn đối tượng',
  '— select an object —':'— chọn một đối tượng —','Edit waypoint':'Chỉnh điểm mốc',
  'Save':'Lưu','Reset trajectory':'Đặt lại quỹ đạo','Generate Trajectory':'Tạo quỹ đạo',
  'Reassign stroke to':'Gán lại nét vẽ cho','Move':'Chuyển','Set as Background':'Đặt làm nền','Set as background':'Đặt làm nền',
  'Assign':'Gán','stroke(s) to':'nét cho',
  'Review Segmentation':'Xem lại phân đoạn','Objects & stroke counts':'Đối tượng & số nét',
  'Edit':'Chỉnh sửa','Generate trajectory':'Tạo quỹ đạo','Sketch name':'Tên bản phác thảo',
  'e.g. butterfly_flower':'ví dụ: butterfly_flower','Cancel':'Hủy',
  'Open drawing canvas →':'Mở vùng vẽ →','Generation Options':'Tùy chọn tạo',
  "You haven't run decomp & segment for this sketch yet.":'Bạn chưa chạy phân rã và phân đoạn cho bản phác thảo này.',
  'Please choose how to proceed:':'Vui lòng chọn cách tiếp tục:',
  '1. Run full AI Pipeline':'1. Chạy toàn bộ quy trình AI',
  'Perform decomposition and segmentation before generating the trajectory.':'Thực hiện phân rã và phân đoạn trước khi tạo quỹ đạo.',
  '2. Use existing segmentation':'2. Dùng kết quả phân đoạn hiện có',
  'Copy bounding boxes and semantics from a previous variant to generate the trajectory directly.':'Sao chép hộp giới hạn và ngữ nghĩa từ một phiên bản trước để tạo quỹ đạo trực tiếp.',
  'Generate Trajectory using Selected':'Tạo quỹ đạo từ lựa chọn',
  'Preview Trajectory':'Xem trước quỹ đạo',
  'Generating animation preview (this might take a minute)...':'Đang tạo bản xem trước hoạt ảnh (có thể mất khoảng một phút)…',
  'Continue':'Tiếp tục','Render Arguments':'Tham số kết xuất',
  'num_iter':'Số vòng lặp (num_iter)','num_frames':'Số khung hình (num_frames)',
  'Start Render':'Bắt đầu kết xuất','Final Animation':'Hoạt ảnh hoàn chỉnh',
  'Loading animation...':'Đang tải hoạt ảnh…','Save GIF':'Lưu GIF','Close':'Đóng',
  'AI System Instructions':'Hướng dẫn hệ thống AI',
  'Decomposition Instruction (Gemini)':'Hướng dẫn phân rã (Gemini)',
  'Trajectory Instruction (Gemini)':'Hướng dẫn quỹ đạo (Gemini)',
  'as a placeholder.':'làm biến giữ chỗ.',
  'Save Changes':'Lưu thay đổi','Review Extracted Objects':'Xem lại các đối tượng đã trích xuất',
  'Gemini extracted these objects from your prompt. Edit before automatic Grounded-DINO + SAM segmentation.':'Gemini đã trích xuất các đối tượng này từ câu lệnh. Hãy chỉnh sửa trước khi Grounded-DINO + SAM tự động phân đoạn.',
  'Action':'Thao tác','Add object':'Thêm đối tượng','Accept & Continue':'Chấp nhận & tiếp tục','Accept & continue':'Chấp nhận & tiếp tục',
  'Decompose Prompts':'Phân rã câu lệnh','Object Pool':'Kho đối tượng',
  'New object name':'Tên đối tượng mới','Add':'Thêm','Add Sentence':'Thêm câu',
  'Save Decomp':'Lưu phân rã','Sentence':'Câu','Delete Sentence':'Xóa câu',
  'Delete':'Xóa','Toggle Keyframe':'Bật/tắt khung hình chính',
  'No objects yet':'Chưa có đối tượng','Select strokes on the canvas to begin.':'Chọn các nét trên vùng vẽ để bắt đầu.',
  'Background':'Nền','background':'nền','No trajectory data':'Chưa có dữ liệu quỹ đạo',
  'Create trajectory':'Tạo quỹ đạo','Free / practice mode':'Chế độ tự do / luyện tập',
  'Auto':'Tự động','Manual':'Thủ công','No task selected':'Chưa chọn tác vụ',
  'No active session':'Không có phiên đang hoạt động','no tasks configured':'chưa cấu hình tác vụ',
  'Analysis ready':'Phân tích đã sẵn sàng','Analyzing object groups…':'Đang phân tích nhóm đối tượng…',
  'Analyzing motion paths…':'Đang phân tích đường chuyển động…',
  'Identifying moving regions and stroke relationships.':'Đang xác định vùng chuyển động và quan hệ giữa các nét.',
  'Evaluating object movement across frames.':'Đang đánh giá chuyển động của đối tượng qua các khung hình.',
  'PREPARING OBJECTS…':'ĐANG CHUẨN BỊ ĐỐI TƯỢNG…',
  'Rendering your animation…':'Đang kết xuất hoạt ảnh…','This may take about a minute.':'Quá trình này có thể mất khoảng một phút.',
  'Rendering failed':'Kết xuất thất bại','Please try again.':'Vui lòng thử lại.',
  'ANIMATION COMPLETE':'HOẠT ẢNH ĐÃ HOÀN TẤT','Your animation is ready!':'Hoạt ảnh của bạn đã sẵn sàng!',
  'Take a moment to review the final result.':'Hãy xem lại kết quả cuối cùng.',
  'Generating…':'Đang tạo…','Starting...':'Đang bắt đầu…','Running...':'Đang chạy…',
  'Saving…':'Đang lưu…','Saved ✓':'Đã lưu ✓','Save results':'Lưu kết quả',
  'No variants yet':'Chưa có phiên bản','None loaded':'Chưa tải dữ liệu',
  'Root Directory (Fallback)':'Thư mục gốc (dự phòng)',
  'Play trajectory preview':'Phát bản xem trước quỹ đạo','Pause trajectory preview':'Tạm dừng bản xem trước quỹ đạo',
  'Play render preview':'Phát bản xem trước kết xuất','Pause render preview':'Tạm dừng bản xem trước kết xuất',
  'e.g. A butterfly hovers above a flower.':'ví dụ: Một con bướm bay lượn trên bông hoa.',
  'Could not generate suggestions. Click to retry.':'Không thể tạo gợi ý. Nhấn để thử lại.',
  'Gemini is analyzing the sketch and generating motion prompts…':'Gemini đang phân tích bản phác thảo và tạo gợi ý chuyển động…',
  'Gemini is preparing prompt suggestions…':'Gemini đang chuẩn bị các gợi ý câu lệnh…',
  'Gemini is revising the motion prompts…':'Gemini đang sửa lại các gợi ý chuyển động…',
  'Revising suggestions…':'Đang sửa các gợi ý…',
  'START AUTO WORKFLOW':'BẮT ĐẦU QUY TRÌNH TỰ ĐỘNG','CONTINUE TO OBJECTS':'TIẾP TỤC ĐẾN ĐỐI TƯỢNG',
  'Assigned Sketch':'Bản phác thảo được giao','Task':'Tác vụ',
  'Stage 1 · Sketch':'Giai đoạn 1 · Bản phác thảo','Choose your starting sketch':'Chọn bản phác thảo ban đầu',
  'Select a sketch to preview it here. You’ll confirm before moving on.':'Chọn một bản phác thảo để xem trước. Bạn sẽ xác nhận trước khi tiếp tục.',
  'Stage 2 · Caption':'Giai đoạn 2 · Câu lệnh','Give the sketch a sense of motion':'Tạo chuyển động cho bản phác thảo',
  'Describe the motion':'Mô tả chuyển động',
  'Choose a suggestion or describe the movement in your own words.':'Chọn một gợi ý hoặc tự mô tả chuyển động.',
  'Stage 3 · Objects':'Giai đoạn 3 · Đối tượng','Shape the moving parts':'Xác định các phần chuyển động',
  'Review the objects and group strokes directly on the canvas.':'Xem lại đối tượng và nhóm các nét trực tiếp trên vùng vẽ.',
  'Stage 4 · Trajectory':'Giai đoạn 4 · Quỹ đạo','Direct the movement':'Điều khiển chuyển động',
  'Choose an object and refine how it travels through the scene.':'Chọn một đối tượng và tinh chỉnh cách nó di chuyển trong cảnh.',
  'Choose an object, then inspect its motion path.':'Chọn một đối tượng, sau đó xem đường chuyển động của nó.',
  'Stage 5 · Render':'Giai đoạn 5 · Kết xuất','Bring your sketch to life':'Làm bản phác thảo sống động',
  'Review the scene, then use Render to create the final animation.':'Xem lại cảnh, sau đó kết xuất để tạo hoạt ảnh cuối cùng.'
  ,'Use a unique object name.':'Hãy dùng tên đối tượng không trùng lặp.'
  ,'Cannot delete the only variant':'Không thể xóa phiên bản duy nhất'
  ,'Variant deleted':'Đã xóa phiên bản','Invalid name':'Tên không hợp lệ'
  ,'Set sketch name first':'Hãy đặt tên bản phác thảo trước','Load a sketch first':'Hãy tải một bản phác thảo trước'
  ,'Load sketch first':'Hãy tải bản phác thảo trước','No sketch selected':'Chưa chọn bản phác thảo'
  ,'Select a sketch first':'Hãy chọn một bản phác thảo trước','Enter a motion description':'Hãy nhập mô tả chuyển động'
  ,'Choose or enter a motion first':'Hãy chọn hoặc nhập chuyển động trước'
  ,'Choose or enter a motion first.':'Hãy chọn hoặc nhập chuyển động trước.'
  ,'Complete the previous stage to continue':'Hãy hoàn tất giai đoạn trước để tiếp tục'
  ,'Complete the previous stage to unlock':'Hoàn tất giai đoạn trước để mở khóa'
  ,'Add at least one object':'Hãy thêm ít nhất một đối tượng'
  ,'Enter object names first':'Hãy nhập tên đối tượng trước'
  ,'Manual edit — assign strokes, then use the Trajectory tab':'Chỉnh sửa thủ công — gán các nét rồi mở thẻ Quỹ đạo'
  ,'Drag the waypoints to adjust the path':'Kéo các điểm mốc để điều chỉnh đường đi'
  ,'Trajectory ready — continue to Render when you are done':'Quỹ đạo đã sẵn sàng — tiếp tục kết xuất khi hoàn tất'
  ,'New variant created with trajectories':'Đã tạo phiên bản mới cùng quỹ đạo'
  ,'No segmentation found. Please choose a fallback or run AI.':'Không tìm thấy kết quả phân đoạn. Hãy chọn phương án dự phòng hoặc chạy AI.'
  ,'Trajectories ready ✓':'Quỹ đạo đã sẵn sàng ✓','Sending to Gemini for trajectories…':'Đang gửi tới Gemini để tạo quỹ đạo…'
  ,'Applying trajectories…':'Đang áp dụng quỹ đạo…','Saved semantic + bbox':'Đã lưu ngữ nghĩa và hộp giới hạn'
  ,'Run segmentation first':'Hãy chạy phân đoạn trước','Uploading…':'Đang tải lên…'
  ,'Need a .svg file':'Cần có tệp .svg','Sketch deleted':'Đã xóa bản phác thảo'
  ,'Applying segmentation & writing files (90%)...':'Đang áp dụng phân đoạn và ghi tệp (90%)…'
  ,'Segmentation applied successfully (100%).':'Đã áp dụng phân đoạn thành công (100%).'
  ,'Gemini localized the requested objects and assigned the matching sketch strokes.':'Gemini đã định vị các đối tượng và gán những nét phác thảo tương ứng.'
  ,'Gemini planned a 20-frame motion path for each object.':'Gemini đã lập đường chuyển động 20 khung hình cho từng đối tượng.'
  ,'The AI result is not ready to revise yet.':'Kết quả AI chưa sẵn sàng để chỉnh sửa.'
  ,'No additional predefined revision is available.':'Không còn bản sửa bổ sung nào.'
  ,'The trajectory revision is ready.':'Bản sửa quỹ đạo đã sẵn sàng.'
  ,'I could not produce another trajectory revision.':'Không thể tạo thêm bản sửa quỹ đạo.'
  ,'Revising trajectory':'Đang chỉnh sửa quỹ đạo','USER':'NGƯỜI DÙNG'
  ,'Thanks — response recorded':'Cảm ơn — phản hồi đã được ghi nhận'
  ,'Study layer not loaded':'Chưa tải lớp nghiên cứu','Fixtures reloaded':'Đã tải lại dữ liệu mẫu'
  ,'Trajectory pointer reset':'Đã đặt lại con trỏ quỹ đạo','Reload the page to apply':'Tải lại trang để áp dụng'
  ,'Please select an object first to assign multiple strokes':'Hãy chọn một đối tượng trước khi gán nhiều nét'
  ,'Select an object':'Hãy chọn một đối tượng','Select an object first':'Hãy chọn một đối tượng trước'
  ,'No strokes!':'Không có nét nào!','Trajectory snapped':'Đã căn quỹ đạo'
  ,'No trajectory to reset':'Không có quỹ đạo để đặt lại','Trajectory reset for selected object':'Đã đặt lại quỹ đạo cho đối tượng được chọn'
  ,'No trajectory data to save':'Không có dữ liệu quỹ đạo để lưu','No semantic assignments to save':'Không có gán ngữ nghĩa để lưu'
  ,'Animation started!':'Đã bắt đầu tạo hoạt ảnh!','Animation complete!':'Hoạt ảnh đã hoàn tất!'
  ,'Enter an object name.':'Hãy nhập tên đối tượng.','Name exists':'Tên đã tồn tại'
  ,'Prompt added':'Đã thêm câu lệnh','Exported _semantic.txt':'Đã xuất _semantic.txt'
  ,'Exported _bbox.txt':'Đã xuất _bbox.txt','Exported _traj.txt':'Đã xuất _traj.txt'
  ,'Failed to load instructions':'Không thể tải hướng dẫn','Instructions updated!':'Đã cập nhật hướng dẫn!'
  ,'Failed to save':'Không thể lưu','Please add at least one prompt with some text':'Hãy thêm ít nhất một câu lệnh có nội dung'
  ,'Decomp prompts saved successfully!':'Đã lưu các câu lệnh phân rã thành công!'
  ,'Render':'Kết xuất','Settings':'Cài đặt','Notifications':'Thông báo'
  ,'Selected Sketch':'Bản phác thảo đã chọn','Motion suggestions':'Gợi ý chuyển động'
  ,'no preview':'không có bản xem trước','Generated animation':'Hoạt ảnh đã tạo'
  ,'Sketch is locked for this task':'Bản phác thảo đã bị khóa cho tác vụ này'
  ,'Gemini prompt generation failed':'Gemini tạo câu lệnh thất bại'
  ,'Gemini returned no motion suggestions':'Gemini không trả về gợi ý chuyển động'
  ,'Preview generation failed':'Tạo bản xem trước thất bại','Segmentation failed':'Phân đoạn thất bại'
  ,'Accept failed':'Chấp nhận thất bại','Upload failed':'Tải lên thất bại','Load failed':'Tải thất bại'
  ,'Delete failed':'Xóa thất bại','Unavailable':'Không khả dụng','Failed':'Thất bại'
  ,'Select strokes':'Chọn nét vẽ','Assign strokes':'Gán nét vẽ','Add motion':'Thêm chuyển động'
};

const UI_VI_PATTERNS=[
  [/^Frame (\d+)$/,m=>`Khung hình ${m[1]}`],
  [/^(\d+) strokes$/,m=>`${m[1]} nét`],[/^(\d+) total$/,m=>`Tổng ${m[1]}`],
  [/^Task (.+)$/,m=>`Tác vụ ${m[1]}`],[/^Task session (.+)$/,m=>`Phiên tác vụ ${m[1]}`],
  [/^Trajectory revision (\d+)$/,m=>`Bản sửa quỹ đạo ${m[1]}`],
  [/^(\d+)\/(\d+) regenerations$/,m=>`${m[1]}/${m[2]} lần tạo lại`],
  [/^Loading "(.+)"…$/,m=>`Đang tải "${m[1]}"…`],[/^Loaded "(.+)" · (\d+) strokes$/,m=>`Đã tải "${m[1]}" · ${m[2]} nét`],
  [/^Drawing canvas ready for "(.+)"$/,m=>`Vùng vẽ đã sẵn sàng cho "${m[1]}"`],
  [/^CLIPasso done · (\d+) strokes$/,m=>`CLIPasso hoàn tất · ${m[1]} nét`],
  [/^Stroke (\d+) → background$/,m=>`Nét ${m[1]} → nền`],[/^Stroke (\d+) → bg$/,m=>`Nét ${m[1]} → nền`],
  [/^Stroke (\d+) → (.+)$/,m=>`Nét ${m[1]} → ${m[2]}`],
  [/^Assigned (\d+) strokes to object$/,m=>`Đã gán ${m[1]} nét cho đối tượng`],
  [/^Created: (.+)$/,m=>`Đã tạo: ${m[1]}`],[/^Removed: (.+)$/,m=>`Đã xóa: ${m[1]}`],[/^Renamed → (.+)$/,m=>`Đã đổi tên → ${m[1]}`],
  [/^Running Grounded-SAM \((\d+)%\)\.\.\.$/,m=>`Đang chạy Grounded-SAM (${m[1]}%)…`],
  [/^Segmentation applied: (\d+) object\(s\)$/,m=>`Đã áp dụng phân đoạn: ${m[1]} đối tượng`],
  [/^Frame (\d+) updated \(Keyframe\)$/,m=>`Đã cập nhật khung hình ${m[1]} (khung hình chính)`],
  [/^✓ (\d+) trajectories generated$/,m=>`✓ Đã tạo ${m[1]} quỹ đạo`],
  [/^Preview error: (.+)$/,m=>`Lỗi xem trước: ${m[1]}`],[/^Render error: (.+)$/,m=>`Lỗi kết xuất: ${m[1]}`],
  [/^Render failed: (.+)$/,m=>`Kết xuất thất bại: ${m[1]}`],[/^Pipeline failed: (.+)$/,m=>`Quy trình thất bại: ${m[1]}`],
  [/^Segmentation failed: (.+)$/,m=>`Phân đoạn thất bại: ${m[1]}`],[/^Save failed: (.+)$/,m=>`Lưu thất bại: ${m[1]}`],
  [/^Upload failed: (.+)$/,m=>`Tải lên thất bại: ${m[1]}`],[/^Load failed: (.+)$/,m=>`Tải thất bại: ${m[1]}`],
  [/^Deleted "(.+)"$/,m=>`Đã xóa "${m[1]}"`],[/^Loading variant: (.+)…$/,m=>`Đang tải phiên bản: ${m[1]}…`]
  ,[/^Could not start session: (.+)$/,m=>`Không thể bắt đầu phiên: ${m[1]}`]
  ,[/^Switch variant failed: (.+)$/,m=>`Chuyển phiên bản thất bại: ${m[1]}`]
  ,[/^CLIPasso failed: (.+)$/,m=>`CLIPasso thất bại: ${m[1]}`]
  ,[/^Recompute failed: (.+)$/,m=>`Tính toán lại thất bại: ${m[1]}`]
  ,[/^gen_traj failed: (.+)$/,m=>`Tạo quỹ đạo thất bại: ${m[1]}`]
  ,[/^Delete failed: (.+)$/,m=>`Xóa thất bại: ${m[1]}`]
  ,[/^Error saving: (.+)$/,m=>`Lỗi khi lưu: ${m[1]}`]
  ,[/^Delete variant "(.+)"\?$/,m=>`Xóa phiên bản "${m[1]}"?`]
  ,[/^Delete folder "(.+)" from data\/processed\?$/,m=>`Xóa thư mục "${m[1]}" khỏi data/processed?`]
  ,[/^Remove “(.+)”\? Its (\d+) strokes? will return to the background\.$/,m=>`Xóa “${m[1]}”? ${m[2]} nét của đối tượng sẽ được trả về nền.`]
  ,[/^Stage (\d+)$/,m=>`Giai đoạn ${m[1]}`]
  ,[/^Need both (.+)\.svg and (.+)\.png$/,m=>`Cần có cả ${m[1]}.svg và ${m[2]}.png`]
  ,[/^Saved (.+)$/,m=>`Đã lưu ${m[1]}`]
];

let interfaceLanguage=localStorage.getItem('os_language')||'vi';
const i18nTextSources=new WeakMap();
const i18nAttributeSources=new WeakMap();
let i18nObserver=null;

function _translateEnglishToVietnamese(value){
  const source=String(value??'');
  const exact=UI_VI[source];
  if(exact) return exact;
  const decorated=source.match(/^([✦⚙✏◻✕▶↑+]\s*)(.+)$/u);
  if(decorated){
    const translated=_translateEnglishToVietnamese(decorated[2]);
    if(translated!==decorated[2]) return decorated[1]+translated;
  }
  for(const [pattern,translate] of UI_VI_PATTERNS){const match=source.match(pattern);if(match) return translate(match);}
  return source;
}
function translateUiString(value){
  const source=String(value??'');
  return interfaceLanguage==='vi'?_translateEnglishToVietnamese(source):source;
}
function _skipI18nNode(node){
  const element=node.nodeType===Node.ELEMENT_NODE?node:node.parentElement;
  return !!element?.closest('script,style,code,textarea,.logo,.sp-name,.skname,.oname,.variant-text,.decomp-chip,.auto-review-rationale');
}
function _localizeTextNode(node){
  if(_skipI18nNode(node)) return;
  const current=node.nodeValue||'';
  const trimmed=current.trim();if(!trimmed) return;
  let source=i18nTextSources.get(node);
  if(!source||current.trim()!==_translateEnglishToVietnamese(source).trim()&&current.trim()!==source.trim()){
    source=current;i18nTextSources.set(node,source);
  }
  const target=interfaceLanguage==='vi'?translateUiString(source.trim()):source.trim();
  const localized=current.replace(trimmed,target);
  if(localized!==current) node.nodeValue=localized;
}
function _localizeAttributes(element){
  if(_skipI18nNode(element)&&element?.tagName!=='TEXTAREA') return;
  const attributes=['placeholder','title','aria-label','alt'];
  let sources=i18nAttributeSources.get(element);if(!sources){sources={};i18nAttributeSources.set(element,sources);}
  for(const attribute of attributes){
    if(!element.hasAttribute?.(attribute)) continue;
    const current=element.getAttribute(attribute)||'';
    const translated=sources[attribute]?_translateEnglishToVietnamese(sources[attribute]):'';
    if(!sources[attribute]||current!==translated&&current!==sources[attribute]) sources[attribute]=current;
    const target=interfaceLanguage==='vi'?translateUiString(sources[attribute]):sources[attribute];
    if(current!==target) element.setAttribute(attribute,target);
  }
}
function localizeInterface(root=document.body){
  if(!root) return;
  if(root.nodeType===Node.TEXT_NODE){_localizeTextNode(root);return;}
  if(root.nodeType===Node.ELEMENT_NODE) _localizeAttributes(root);
  const walker=document.createTreeWalker(root,NodeFilter.SHOW_ELEMENT|NodeFilter.SHOW_TEXT);
  let node;while((node=walker.nextNode())){if(node.nodeType===Node.TEXT_NODE)_localizeTextNode(node);else _localizeAttributes(node);}
  const explicit=[];
  if(root.nodeType===Node.ELEMENT_NODE&&root.matches?.('[data-i18n-key]')) explicit.push(root);
  if(root.querySelectorAll) explicit.push(...root.querySelectorAll('[data-i18n-key]'));
  explicit.forEach(element=>{
    const key=element.dataset.i18nKey||'';
    element.textContent=interfaceLanguage==='vi'?_translateEnglishToVietnamese(key):key;
  });
}
function _syncLanguageSwitch(){
  document.documentElement.lang=interfaceLanguage;
  document.querySelectorAll('.language-option').forEach(button=>{
    const active=button.dataset.language===interfaceLanguage;
    button.classList.toggle('is-active',active);button.setAttribute('aria-pressed',String(active));
  });
}
function setLanguage(language){
  interfaceLanguage=language==='en'?'en':'vi';localStorage.setItem('os_language',interfaceLanguage);
  localizeInterface(document.body);_syncLanguageSwitch();
}
function initializeLanguage(){
  interfaceLanguage=localStorage.getItem('os_language')||'vi';
  localizeInterface(document.body);_syncLanguageSwitch();
  i18nObserver=new MutationObserver(mutations=>{
    for(const mutation of mutations){
      if(mutation.type==='characterData') _localizeTextNode(mutation.target);
      else if(mutation.type==='attributes') _localizeAttributes(mutation.target);
      else mutation.addedNodes.forEach(localizeInterface);
    }
  });
  i18nObserver.observe(document.body,{subtree:true,childList:true,characterData:true,attributes:true,attributeFilter:['placeholder','title','aria-label','alt']});
}
window.setLanguage=setLanguage;

let notificationsEnabled = localStorage.getItem('os_notifications') === '1';

function _isCriticalToast(msg){
  return /failed|failure|error|could not|invalid|cannot|locked|not found|need |no sketch|select .+ first|enter .+ first|set .+ first/i.test(String(msg));
}
function toast(msg, opts={}){
  const critical = opts===true || opts?.critical || _isCriticalToast(msg);
  if(!notificationsEnabled && !critical) return;
  const container=document.getElementById('toastContainer');
  if(!container) return;
  const el=document.createElement('div');el.className='toast-item';el.textContent=msg;container.appendChild(el);
  setTimeout(()=>{el.classList.add('out');setTimeout(()=>el.remove(),220);},3000);
}

function setNotifications(on){
  notificationsEnabled=!!on;
  localStorage.setItem('os_notifications', notificationsEnabled?'1':'0');
  const input=document.getElementById('notificationsToggle');
  if(input){ input.checked=notificationsEnabled; input.setAttribute('aria-checked',String(notificationsEnabled)); }
}
function toggleSettings(force){
  const pop=document.getElementById('settingsPopover'), btn=document.getElementById('settingsButton');
  if(!pop||!btn) return;
  const open=force===undefined?pop.hidden:!!force;
  pop.hidden=!open; btn.setAttribute('aria-expanded',String(open));
  if(open) document.getElementById('notificationsToggle')?.focus();
}
document.addEventListener('pointerdown',e=>{
  if(!e.target.closest('.settings-wrap')) toggleSettings(false);
});
document.addEventListener('keydown',e=>{ if(e.key==='Escape') toggleSettings(false); });

/* IndexedDB */
let db;
async function initDB(){
  return new Promise((res,rej)=>{
    const r=indexedDB.open('msk_v7',1);
    r.onupgradeneeded=e=>{const d=e.target.result;['sketches','assignments','trajectories','prompts','variations'].forEach(n=>{if(!d.objectStoreNames.contains(n)){const s=d.createObjectStore(n,{keyPath:'id'});if(n!=='sketches') s.createIndex('sketchId','sketchId');}});};
    r.onsuccess=()=>{db=r.result;res()};r.onerror=()=>rej(r.error);
  });
}
const txs=(s,m='readonly')=>db.transaction(s,m).objectStore(s);
const dbP=(s,r)=>new Promise((res,rej)=>{const q=txs(s,'readwrite').put(r);q.onsuccess=()=>res();q.onerror=()=>rej(q.error)});
const dbG=(s,k)=>new Promise((res,rej)=>{const q=txs(s).get(k);q.onsuccess=()=>res(q.result);q.onerror=()=>rej(q.error)});
const dbA=(s,idx=null,val=null)=>new Promise((res,rej)=>{const os=txs(s);const q=idx?os.index(idx).getAll(val):os.getAll();q.onsuccess=()=>res(q.result);q.onerror=()=>rej(q.error)});
const dbD=(s,k)=>new Promise((res,rej)=>{const q=txs(s,'readwrite').delete(k);q.onsuccess=()=>res();q.onerror=()=>rej(q.error)});
const uid=()=>Math.random().toString(36).slice(2)+Date.now().toString(36);

/* State */
let sketches=[],cur=null;
let objects=[],assigns=[],trajs=[],prompts=[];
let allTrajs=[],variations=[],curVarId=null;
let selObj=null,selStroke=null;
let tool='select',frame=0,totalF=20;
let isDraggingWP=false,_wpDragMoved=false,playIv=null,framePlaybackContext=null;
let isBoxSelecting=false;
let boxStart={x:0,y:0};
let boxCur={x:0,y:0};
let skipNextClick=false; // Ngăn chặn sự kiện click lẻ sau khi thả drag
let canvasZoom=1;
let recentlyAssignedStrokeIds=new Set();
let recentlyAssignedObjectId=null;
let pendingNewSketchName='';
let segProgIv=null;
let curVariants=[],curPromptId=null;
const TRAJ_SCALE=1;
const COLS=['#3A9AFF','#FF7043','#66BB6A','#AB47BC','#FFA726','#26C6DA','#EC407A','#8D6E63','#78909C','#D4E157'];

/* ════════ Mode + study state ════════ */
let authorMode = localStorage.getItem('os_mode') || 'manual';
let studyConfig = { practice_pool: [], tasks: [], max_regenerations: 3 };
let MAX_REGENERATIONS = 3;
let studySketchPool = [];          // [{name, thumbnail_path}]
let taskMode = false;              // true once a controlled task is running
let manualOverrideLocked = false;  // one-way: true once EDIT MANUALLY is chosen, blocks AUTO for the rest of the task
let lockedSketch = null;
let sessionId = null;
let sessionStartTs = null;
let workflowTiming = null;
let verifyState = null;            // { stage:'objects'|'trajectory', regenCount:0, feedback:'' }
let strokeSel = new Set();         // §22 — Manual multi-stroke selection pending object assignment
let sketchConfirmed = false;
let selectedMotionIndex = -1;
let highestStepReached = 0;
let _loadSketchRequest = 0;
let _leftTransitionTimer = null;
let _modeTransitionTimer = null;

/* Controlled experiment state. Fixture paths remain server-side. */
const EXPERIMENT_CONTROLLED_MODE = true;
// const CONTROLLED_FIXTURE_ORDER = ['physic','pouring8','windmill','carbe4','cat12'];
// const CONTROLLED_FIXTURE_ORDER = ['physic','image14','windmill','snail','skydive'];
const CONTROLLED_FIXTURE_ORDER = ['darts','image3','cook','image14','physic'];
const CONTROLLED_FIXTURE_NAMES = new Set(CONTROLLED_FIXTURE_ORDER);
const AUTO_OBJECTS_WAIT_MS = 10000;
const AUTO_TRAJECTORY_WAIT_MS = 20000;
const AUTO_FRAME_INTERVAL_MS = 300;
const STAGE_5_FRAME_INTERVAL_MS = 200;
const RENDER_WAIT_MS = 60000;
const AUTO_TYPEWRITER_CHAR_MS = 25;
const AUTO_OBJECT_ROW_STAGGER_MS = 170;
const AUTO_OBJECT_COLOR_REVEAL_MS = 320;
const AUTO_TRAJECTORY_REVEAL_MS = 560;
let controlledFixtureCatalog = new Map();
const generatedMotionSuggestions = new Map();
const motionSuggestionRequests = new Map();

let autoWorkflowStarted = false;
let autoProcessingStage = null;
let objectRevision = 1;
let trajectoryRevision = 1;
let autoReviewStage = null;
let autoRationale = '';
let revisionRequests = [];
let fixtureName = null;
let autoAcceptedObjects = false;
let autoAcceptedTrajectory = false;
let autoAgentPhase = 'idle';
let autoTypedRationale = '';
let autoRevisionChatBusy = false;
let autoRevisionChatPreviousFocus = null;
let autoVisibleObjectIds = new Set();
let autoObjectRevealAlpha = new Map();
let autoNewlyRevealedObjectId = null;
let autoTrajectoryVisible = false;
let autoTrajectoryPathAlpha = 0;
let autoObjectPresentationComplete = false;
let autoTrajectoryPresentationComplete = new Set();
let autoSemanticFixtureData = null;
let autoTrajectoryFixtureData = new Map();
let autoAppliedTrajectoryRevision = null;
let renderStageState = 'preview';
let renderPhase = 'preview'; // 'preview' | 'rendering' | 'complete' — Stage 5 controlled-AUTO render flow
let _renderWaitTimer = null;
let autoPresentationGeneration = 0;
let autoPresentationRunning = false;
const autoPresentationTimeouts = new Set();
const autoPresentationAnimations = new Set();

function _controlledAutoActive(){
  return EXPERIMENT_CONTROLLED_MODE && authorMode==='auto' && autoWorkflowStarted && !!fixtureName;
}

function resetControlledAutoState(){
  closeAutoRevisionChat({restoreFocus:false});
  _cancelAutoPresentation();
  autoWorkflowStarted=false;
  autoProcessingStage=null;
  objectRevision=1;
  trajectoryRevision=1;
  autoReviewStage=null;
  autoRationale='';
  autoTypedRationale='';
  autoAgentPhase='idle';
  autoVisibleObjectIds=new Set();
  autoObjectRevealAlpha=new Map();
  autoNewlyRevealedObjectId=null;
  autoTrajectoryVisible=false;
  autoTrajectoryPathAlpha=0;
  autoObjectPresentationComplete=false;
  autoTrajectoryPresentationComplete=new Set();
  autoSemanticFixtureData=null;
  autoTrajectoryFixtureData=new Map();
  autoAppliedTrajectoryRevision=null;
  revisionRequests=[];
  fixtureName=null;
  autoAcceptedObjects=false;
  autoAcceptedTrajectory=false;
  manualOverrideLocked=false;
  clearTimeout(_renderWaitTimer);
  _renderWaitTimer=null;
  renderPhase='preview';
  renderStageState='preview';
  const renderOverlay=document.getElementById('renderWaitOverlay');
  if(renderOverlay){
    renderOverlay.hidden=true;
    renderOverlay.dataset.state='loading';
    const label=renderOverlay.querySelector('.render-wait-label'); if(label) label.textContent='Rendering your animation…';
    const sub=renderOverlay.querySelector('.render-wait-sublabel'); if(sub) sub.textContent='This may take about a minute.';
  }
  document.body.classList.remove('controlled-auto-active','auto-workflow-processing');
  document.querySelectorAll('.step.auto-processing').forEach(element=>element.classList.remove('auto-processing'));
  const request=document.getElementById('autoReviewRequest'); if(request) request.value='';
  _renderAutoAgentPanel();
  applyMode();
}

function _onObjectsStage(){ return document.getElementById('step-segment')?.classList.contains('act'); }
function showAssignChip(){
  const chip=document.getElementById('assignChip'); if(!chip) return;
  document.getElementById('acCount').textContent=strokeSel.size;
  const wrap=document.getElementById('acObjs');
  const ids=[...strokeSel];
  const ownerIds=new Set(ids.map(sid=>assigns.find(a=>a.strokeId===sid)?.objectId||null));
  const currentOwnerId=ownerIds.size===1?[...ownerIds][0]:null;
  wrap.innerHTML = objects.filter(o=>!o.isBackground).map(o=>{
    const isCurrent=o.id===currentOwnerId;
    return `<span class="ac-obj ${isCurrent?'current':''}" aria-pressed="${isCurrent}" onclick="assignSelectionTo('${o.id}')"><span class="dot" style="background:${o.color}"></span>${o.name}</span>`;
  }).join('') || '<span class="ac-label" style="color:var(--txt3)">no objects yet — use “New object”</span>';
  chip.hidden = strokeSel.size===0;
}
function syncReassignPanelFromSelection(){
  const panel=document.getElementById('reassignPanel');
  if(!panel) return;
  if(strokeSel.size!==1){
    selStroke=null;
    panel.classList.remove('show');
    return;
  }
  selStroke=[...strokeSel][0];
  const assignment=assigns.find(item=>item.strokeId===selStroke);
  selObj=assignment?.objectId||null;
  populateRtgt();
  panel.classList.add('show');
}
function clearStrokeSelection(){
  if(strokeSel && strokeSel.size) strokeSel.clear();
  const chip=document.getElementById('assignChip'); if(chip) chip.hidden=true;
  syncReassignPanelFromSelection();
  renderSGrid();
  if(cur && document.getElementById('mc')?._sc) redraw();
}
async function assignSelectionTo(objectId){
  if(!cur||!strokeSel.size) return;
  const ids=[...strokeSel];
  const alreadyOwnedByTarget=ids.every(sid=>assigns.find(a=>a.strokeId===sid)?.objectId===objectId);
  if(alreadyOwnedByTarget) return;
  for(const sid of ids){
    const prev=assigns.find(a=>a.strokeId===sid);
    if(prev){ await dbD('assignments',prev.id); assigns=assigns.filter(a=>a.id!==prev.id); }
    const na={id:uid(),sketchId:cur.id,strokeId:sid,objectId};
    await dbP('assignments',na); assigns.push(na);
  }
  logEvent('manual_assign',{count:ids.length});
  strokeSel.clear();
  document.getElementById('assignChip').hidden=true;
  renderObjList(); renderSGrid && renderSGrid(); redraw();
  await recomputeBbox({silent:true});
}
function assignChipNewObject(){
  if(!strokeSel.size||!cur) return;
  const trigger=document.getElementById('acNewObjectBtn');
  if(!trigger||trigger.querySelector('input.ac-new-input')) return;
  trigger.classList.add('editing');
  trigger.textContent='';
  const input=document.createElement('input');
  input.type='text';
  input.className='ac-new-input';
  input.placeholder='Object name';
  input.maxLength=64;
  input.autocomplete='off';
  trigger.appendChild(input);
  input.focus();

  let settled=false;
  const cancel=()=>{
    if(settled) return; settled=true;
    trigger.classList.remove('editing');
    trigger.textContent='+ New object';
  };
  const confirmCreate=async()=>{
    if(settled) return;
    const name=input.value.trim();
    if(!name) return;
    if(objects.some(o=>o.name.trim().toLowerCase()===name.toLowerCase())){
      toast('Use a unique object name.',{critical:true});
      input.focus(); input.select();
      return;
    }
    settled=true;
    trigger.classList.remove('editing');
    trigger.textContent='+ New object';
    const oid=await createObject(name,{enterAssign:false});
    if(oid) await assignSelectionTo(oid);
  };
  input.addEventListener('click',e=>e.stopPropagation());
  input.addEventListener('keydown',e=>{
    if(e.key==='Enter'){ e.preventDefault(); confirmCreate(); }
    else if(e.key==='Escape'){ e.preventDefault(); cancel(); }
  });
  input.addEventListener('blur',()=>{ if(input.value.trim()) confirmCreate(); else cancel(); });
}

function setMode(m, opts={}){
  if(m==='auto'&&manualOverrideLocked&&!opts.force) return;
  if((taskMode || (autoWorkflowStarted&&authorMode==='auto'&&m==='manual')) && !opts.force) return;
  if(m!=='manual'&&m!=='auto') return;
  if(m===authorMode) return;
  const body=document.body;
  body.classList.remove('mode-to-manual','mode-to-auto','mode-changing');
  body.classList.add('mode-changing',m==='auto'?'mode-to-auto':'mode-to-manual');
  authorMode = m;
  localStorage.setItem('os_mode', m);
  applyMode();
  clearTimeout(_modeTransitionTimer);
  _modeTransitionTimer=setTimeout(()=>body.classList.remove('mode-changing','mode-to-manual','mode-to-auto'),480);
  logEvent('mode_change',{mode:m});
}
function applyMode(){
  document.body.dataset.mode = authorMode;
  document.querySelectorAll('.mt-btn').forEach(b=>{
    const active=b.dataset.mode===authorMode;
    b.classList.toggle('act',active);
    b.setAttribute('aria-pressed',String(active));
  });
  const mt=document.getElementById('modeToggle'); if(mt) mt.classList.toggle('locked', taskMode||_controlledAutoActive());
  const autoBtn=document.querySelector('.mt-btn[data-mode="auto"]');
  if(autoBtn){ autoBtn.disabled=manualOverrideLocked; autoBtn.setAttribute('aria-disabled',String(manualOverrideLocked)); }
  applyModeVisibility();
  updateCaptionCta();
  updateStageAvailability();
  updateRailIndicator();
  _updateManualReturnControls();
  if(cur) redraw();
}
function _updateManualReturnControls(){
  const el=document.getElementById('manualReturnControls');
  if(!el) return;
  const step=document.body.dataset.stage;
  el.hidden=!(authorMode==='manual'&&manualOverrideLocked&&(step==='segment'||step==='traj'));
}
// Phase 4 §21/§23: the AI-trigger buttons are gone from the participant UI; Auto mode
// auto-generates on stage entry. This only toggles the hand-authoring hints + AI pills.
function applyModeVisibility(){
  const auto = authorMode==='auto';
  document.getElementById('objAiPill')?.toggleAttribute('hidden', !auto);
  document.getElementById('trajAiPill')?.toggleAttribute('hidden', !auto);
}

/* §27 — slide the rail indicator under the active step node */
function updateRailIndicator(){
  const ind=document.getElementById('railIndicator');
  const active=document.querySelector('.rail-steps .step.act');
  if(!ind||!active) return;
  ind.style.left = active.offsetLeft + 'px';
  ind.style.width = active.offsetWidth + 'px';
}
window.addEventListener('resize', updateRailIndicator);

/* ════════ Study config ════════ */
async function loadStudyConfig(){
  try{
    const c = await fetch('/api/study/config').then(r=>r.json());
    studyConfig = c || studyConfig;
    MAX_REGENERATIONS = studyConfig.max_regenerations ?? 3;
  }catch{ /* study endpoints optional */ }
}

/* ════════ Silent action logging ════════ */
function logEvent(event, data){
  if(!sessionId) return;
  try{
    const body = JSON.stringify({ session_id: sessionId, event, data: data||{}, t: Math.round(performance.now() - (sessionStartTs||performance.now())) });
    if(navigator.sendBeacon) navigator.sendBeacon('/api/study/log', new Blob([body],{type:'application/json'}));
    else fetch('/api/study/log',{method:'POST',headers:{'Content-Type':'application/json'},body,keepalive:true});
  }catch{}
}

function _workflowTimingId(){
  try{
    if(crypto.randomUUID) return crypto.randomUUID().replace(/-/g,'');
  }catch{}
  return `${Date.now().toString(36)}${Math.random().toString(36).slice(2)}`;
}
function _resetWorkflowTiming(){ workflowTiming=null; }
function _startWorkflowTiming(){
  if(workflowTiming&&!workflowTiming.saved) return;
  const now=performance.now(),at=new Date().toISOString();
  workflowTiming={
    workflowId:_workflowTimingId(),
    startedPerf:now,
    continueToObjectsAt:at,
    activeStage:null,
    activeStageStartedPerf:null,
    activeStageStartedAt:null,
    stage2DurationMs:0,
    stage4DurationMs:0,
    stage2Intervals:[],
    stage4Intervals:[],
    saved:false
  };
}
function _timedWorkflowStage(stage){
  if(stage==='segment') return {durationKey:'stage2DurationMs',intervalsKey:'stage2Intervals'};
  if(stage==='traj') return {durationKey:'stage4DurationMs',intervalsKey:'stage4Intervals'};
  return null;
}
function _trackWorkflowStageTransition(nextStage){
  if(!workflowTiming||workflowTiming.saved) return;
  const next=_timedWorkflowStage(nextStage);
  if(workflowTiming.activeStage===nextStage) return;
  const now=performance.now(),at=new Date().toISOString();
  const active=_timedWorkflowStage(workflowTiming.activeStage);
  if(active&&workflowTiming.activeStageStartedPerf!==null){
    const duration=Math.max(0,Math.round(now-workflowTiming.activeStageStartedPerf));
    workflowTiming[active.durationKey]+=duration;
    workflowTiming[active.intervalsKey].push({
      entered_at:workflowTiming.activeStageStartedAt,
      exited_at:at,
      duration_ms:duration
    });
  }
  workflowTiming.activeStage=next?nextStage:null;
  workflowTiming.activeStageStartedPerf=next?now:null;
  workflowTiming.activeStageStartedAt=next?at:null;
}
function _saveWorkflowTiming(){
  if(!workflowTiming||workflowTiming.saved) return;
  _trackWorkflowStageTransition(null);
  const renderPerf=performance.now(),renderAt=new Date().toISOString();
  const totalDuration=Math.max(0,Math.round(renderPerf-workflowTiming.startedPerf));
  const taskId=_pendingTask?.id||null;
  const sampleName=(typeof _renderFixtureName==='function'?_renderFixtureName():null)||_activePreName||cur?.name||null;
  const firstStage2=workflowTiming.stage2Intervals[0]||null;
  const lastStage2=workflowTiming.stage2Intervals[workflowTiming.stage2Intervals.length-1]||null;
  const firstStage4=workflowTiming.stage4Intervals[0]||null;
  const lastStage4=workflowTiming.stage4Intervals[workflowTiming.stage4Intervals.length-1]||null;
  const payload={
    workflow_id:workflowTiming.workflowId,
    session_id:sessionId||null,
    participant_id:_pendingPid||null,
    user_id:_pendingPid||null,
    task_id:taskId,
    experiment_name:_pendingTask?.experiment_name||taskId,
    sample_name:sampleName,
    authoring_mode:authorMode,
    continue_to_objects_clicked_at:workflowTiming.continueToObjectsAt,
    render_clicked_at:renderAt,
    stage_2_name:'objects',
    stage_2_entered_at:firstStage2?.entered_at||null,
    stage_2_exited_at:lastStage2?.exited_at||null,
    stage_2_duration_ms:workflowTiming.stage2DurationMs,
    stage_2_duration_seconds:+(workflowTiming.stage2DurationMs/1000).toFixed(3),
    stage_2_intervals:workflowTiming.stage2Intervals,
    stage_4_name:'trajectory',
    stage_4_entered_at:firstStage4?.entered_at||null,
    stage_4_exited_at:lastStage4?.exited_at||null,
    stage_4_duration_ms:workflowTiming.stage4DurationMs,
    stage_4_duration_seconds:+(workflowTiming.stage4DurationMs/1000).toFixed(3),
    stage_4_intervals:workflowTiming.stage4Intervals,
    total_duration_ms:totalDuration,
    total_duration_seconds:+(totalDuration/1000).toFixed(3)
  };
  workflowTiming.saved=true;
  try{
    const body=JSON.stringify(payload);
    const queued=navigator.sendBeacon&&navigator.sendBeacon('/api/study/workflow-timing',new Blob([body],{type:'application/json'}));
    if(!queued) fetch('/api/study/workflow-timing',{method:'POST',headers:{'Content-Type':'application/json'},body,keepalive:true}).catch(()=>{});
  }catch{}
}

/* ════════ Researcher panel ════════ */
function toggleDevPanel(show){
  const p=document.getElementById('devPanel'); if(!p) return;
  p.hidden = (show===undefined) ? !p.hidden : !show;
  if(!p.hidden) populateDevPanel();
}
function populateDevPanel(){
  const sel=document.getElementById('devTaskSelect');
  const tasks=studyConfig.tasks||[];
  if(sel && sel.dataset.count!==String(tasks.length)){
    sel.innerHTML = tasks.map(t=>`<option value="${t.id}">${t.id} · ${t.sketch} · ${t.mode}</option>`).join('') || '<option value="">no tasks configured</option>';
    sel.dataset.count=String(tasks.length);
  }
  const info=document.getElementById('devSessionInfo');
  if(info) info.textContent = sessionId ? `Task session ${sessionId}` : 'Free / practice mode';

  const chk=document.getElementById('devStudyMode');
  if(chk) chk.checked = !!window.OSStudy?.enabled;
  const wait=document.getElementById('devRenderWait');
  if(wait && window.OSStudy?.fixtures) wait.value = OSStudy.renderWaitSeconds();
  const tp=document.getElementById('devTrajPointer');
  if(tp){
    tp.textContent = (window.OSStudy?.enabled && studySketchId)
      ? `Trajectory pointer: ${OSStudy.trajPointer(studySketchId)} / ${OSStudy.trajCount(studySketchId)}`
      : 'Trajectory pointer: —';
  }
  const fs=document.getElementById('devFixtureSec');
  if(fs) fs.style.display = window.OSStudy ? '' : 'none';
}
document.addEventListener('keydown',e=>{
  if(e.ctrlKey && e.shiftKey && (e.key==='D'||e.key==='d')){ e.preventDefault(); toggleDevPanel(); }
});
function devLaunchTask(){
  const id=document.getElementById('devTaskSelect')?.value;
  const t=(studyConfig.tasks||[]).find(x=>x.id===id);
  if(!t){ toast('No task selected'); return; }
  showStartTaskGate(t, document.getElementById('devParticipant')?.value||'');
}
async function devExportLog(){
  if(!sessionId){ toast('No active session'); return; }
  window.open(`/api/study/session/${sessionId}/export`,'_blank');
}

/* ════════ Start Task gate ════════ */
let _pendingTask=null, _pendingPid='';
function showStartTaskGate(task, participantId){
  _pendingTask=task; _pendingPid=participantId||'';
  document.getElementById('stsTitle').textContent = `Task ${task.id}`;
  document.getElementById('stsSketch').textContent = task.sketch;
  document.getElementById('stsCaption').textContent = task.caption;
  document.getElementById('stsMode').textContent = task.mode==='auto'?'Auto':'Manual';
  document.getElementById('stsThumb').src = `/omniscribble_processed/${task.sketch}/${task.sketch}.png`;
  document.getElementById('startTaskScreen').hidden=false;
}
async function startTask(){
  const task=_pendingTask; if(!task) return;
  try{
    const r=await fetch('/api/study/session/start',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({participant_id:_pendingPid, task_id:task.id})});
    const d=await r.json(); if(!r.ok) throw new Error(d.detail||'start failed');
    sessionId=d.session_id; sessionStartTs=performance.now();
  }catch(err){ toast(`Could not start session: ${err.message}`); return; }

  _resetWorkflowTiming();
  taskMode=true; lockedSketch=task.sketch;
  authorMode = task.mode==='auto'?'auto':'manual';
  localStorage.setItem('os_mode',authorMode);
  applyMode();
  renderSketchPicker();
  document.getElementById('startTaskScreen').hidden=true;

  if(window.OSStudy?.enabled){ studySketchId=task.sketch; OSStudy.resetPointer?.(task.sketch); }
  const promptEl=document.getElementById('aiPrompt');
  if(promptEl) promptEl.value=task.caption;
  await loadProcessedSketch(task.sketch,{autoConfirm:!!task.skip_selection_stages,caption:task.caption});
  if(promptEl) promptEl.value=task.caption;
  handleCaptionInput();
  // skip_selection_stages == sketch + caption are provided (no free picker / no typing);
  // the participant still starts from Caption so both the Auto (Decomp) and Manual
  // (+ Add / Objects) entry points stay reachable.
  logEvent('task_start',{task_id:task.id, mode:authorMode, participant:_pendingPid, skip_selection:!!task.skip_selection_stages});
  populateDevPanel();
}
async function stopSession(){
  if(!sessionId) return;
  try{
    await fetch('/api/study/session/stop',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({session_id:sessionId}), keepalive:true});
  }catch{}
}

/* ════════ Inline verification bar (Auto mode) ════════ */
let _verifyResolve=null;
function openVerifyBar(stage, opts={}){
  hideGenOverlay();   // the proposal is on screen now — drop the "generating" pulse
  verifyState={ stage, regenCount:opts.regenCount||0, feedback:'' };
  document.getElementById('vbLabel').textContent =
    stage==='objects' ? 'Review the proposed objects' : 'Review the proposed trajectory';
  document.getElementById('vbRegen').hidden=true;
  document.getElementById('vbFeedback').value='';
  const rb=document.getElementById('vbRegenBtn');
  const canRegen = verifyState.regenCount < MAX_REGENERATIONS;
  rb.disabled = !canRegen;
  document.getElementById('vbCounter').textContent = `${verifyState.regenCount}/${MAX_REGENERATIONS} regenerations`;
  document.getElementById('verifyBar').hidden=false;
  const railId = stage==='objects' ? 'step-segment' : 'step-traj';
  document.getElementById(railId)?.classList.add('reviewing');
  return new Promise(res=>{ _verifyResolve=res; });
}
function _closeVerifyBar(){
  document.getElementById('verifyBar').hidden=true;
  document.querySelectorAll('.stage-rail .step.reviewing').forEach(e=>e.classList.remove('reviewing'));
}
function _resolveVerify(v){ if(_verifyResolve){ const r=_verifyResolve; _verifyResolve=null; _closeVerifyBar(); r(v); } }
function verifyAccept(){ logEvent('verify_accept',{stage:verifyState?.stage}); _resolveVerify('accept'); }
function verifyEdit(){ logEvent('verify_edit',{stage:verifyState?.stage}); _resolveVerify('edit'); }
function verifyToggleRegen(){ const el=document.getElementById('vbRegen'); el.hidden=!el.hidden; if(!el.hidden) document.getElementById('vbFeedback').focus(); }
function verifyRegenerate(){
  const fb=(document.getElementById('vbFeedback').value||'').trim();
  logEvent('verify_regenerate',{stage:verifyState?.stage, feedback:fb, attempt:(verifyState?.regenCount||0)+1});
  _resolveVerify({regenerate:fb});
}

/* Proposed-segmentation helpers — proposals live on the real canvas in accent style
   until Accept settles them into normal ink. */
function _accentColor(){ return (getComputedStyle(document.body).getPropertyValue('--accent')||'#7C5CD6').trim(); }
async function _clearProposed(){
  for(const o of objects.filter(o=>o._proposed)){ try{ await dbD('assignments','meta_'+o.id); }catch{} }
  for(const a of assigns.filter(a=>a._proposed)){ try{ await dbD('assignments',a.id); }catch{} }
  objects = objects.filter(o=>!o._proposed);
  assigns = assigns.filter(a=>!a._proposed);
}
async function _applyProposedSegmentation(d2){
  if(!cur) return;
  await _clearProposed();
  let ci=objects.length; const nameToId={};
  for(const name of (d2.objects||[])){
    const oid='obj_'+uid(); const color=COLS[ci++%COLS.length];
    await dbP('assignments',{id:'meta_'+oid,sketchId:cur.id,_type:'ometa',objectId:oid,name,color,isBackground:false});
    objects.push({id:oid,name,color,isBackground:false,sketchId:cur.id,_proposed:true});
    nameToId[name.toLowerCase()]=oid;
  }
  for(const [name,strokeIds] of Object.entries(d2.semantic||{})){
    const oid=nameToId[String(name).toLowerCase()]; if(!oid) continue;
    for(const sid of (strokeIds||[])){
      const a={id:uid(),sketchId:cur.id,strokeId:sid,objectId:oid,_proposed:true};
      await dbP('assignments',a); assigns.push(a);
    }
  }
  renderObjList(); renderSGrid();
}
function _semanticSnapshot(){
  const sem={};
  for(const o of objects){
    const ids=assigns.filter(a=>a.objectId===o.id).map(a=>a.strokeId);
    if(ids.length) sem[o.name]=ids;
  }
  return sem;
}
function _settleProposed(){
  objects.forEach(o=>{ delete o._proposed; });
  assigns.forEach(a=>{ delete a._proposed; });
  trajs.forEach(t=>{ delete t._proposed; });
  allTrajs.forEach(t=>{ delete t._proposed; });
  renderObjList(); redraw();
}

function setSegPreview(url){const box=document.getElementById('segPreview'),img=document.getElementById('segPreviewImg');if(!box||!img) return;if(!url){img.removeAttribute('src');box.classList.remove('show');return;}img.src=url;box.classList.add('show');}
function resetSegmentationState(){if(segProgIv){clearInterval(segProgIv);segProgIv=null;}const s=document.getElementById('segStatus');if(s) s.textContent='';setSegProgress(-1);setSegPreview(null);}
function setSegProgress(pct){const wrap=document.getElementById('segProg'),fill=document.getElementById('segProgFill'),label=document.getElementById('segProgLabel');if(!wrap||!fill||!label) return;if(pct<0){wrap.classList.remove('show');fill.style.width='0%';label.textContent='0%';return;}const p=Math.max(0,Math.min(100,Math.round(pct)));wrap.classList.add('show');fill.style.width=`${p}%`;label.textContent=`${p}%`;}

/* ═══ SEGMENTATION REVIEW MODAL ══════════════════════════════════════ */
let _srmResolve = null;
let _srmSelId = null;
let _srmObjs = [], _srmAssigns = [], _srmStrokes = [], _srmCW = 0, _srmCH = 0;

function _srmOpen(objectsData, assignsData, strokesData, canvasW, canvasH) {
  return new Promise(resolve => {
    _srmResolve = resolve;
    _srmObjs = objectsData.map(o => ({...o}));
    _srmAssigns = assignsData.map(a => ({...a}));
    _srmStrokes = strokesData;
    _srmCW = canvasW; _srmCH = canvasH;
    _srmSelId = _srmObjs[0]?.id || null;
    document.getElementById('segReviewOverlay').classList.add('show');
    _srmRender();
    // Redraw on resize
    setTimeout(_srmDrawCanvas, 60);
  });
}

function _srmClose(accepted) {
  document.getElementById('segReviewOverlay').classList.remove('show');
  const res = _srmResolve; _srmResolve = null;
  if (res) res(accepted ? { objects: _srmObjs, assigns: _srmAssigns } : null);
}

function srmCancel() { _srmClose(false); }
function srmAccept() { _srmClose(true); }

function _srmRender() {
  _srmRenderSidebar();
  _srmDrawCanvas();
}

function _srmRenderSidebar() {
  const cnts = {};
  for (const a of _srmAssigns) cnts[a.objectId] = (cnts[a.objectId]||0) + 1;
  const bgCnt = _srmStrokes.length - new Set(_srmAssigns.map(a=>a.strokeId)).size;



  // Object list
  document.getElementById('srmObjList').innerHTML =
    _srmObjs.map(o => `
      <div class="srm-obj-row ${o.id===_srmSelId?'active':''}" onclick="_srmSelObj('${o.id}')">
        <div class="srm-swatch" style="background:${o.color}"></div>
        <span class="srm-obj-name">${o.name}</span>
        <span class="srm-cnt">${cnts[o.id]||0}</span>
      </div>`).join('') +
    `<div class="srm-obj-row ${_srmSelId==='__bg__'?'active':''}" onclick="_srmSelObj('__bg__')">
      <div class="srm-swatch" style="background:#CCCCCC;border-color:rgba(0,0,0,0.1)"></div>
      <span class="srm-obj-name">background</span>
      <span class="srm-cnt bg">${bgCnt}</span>
    </div>`;

  // Status
  document.getElementById('srmStatus').textContent =
    `${_srmStrokes.length} strokes · ${_srmObjs.length} objects · ${bgCnt} background`;
}

function _srmSelObj(id) {
  _srmSelId = id;
  _srmRender();
}

function _srmDrawCanvas() {
  const canvas = document.getElementById('srmCanvas');
  if (!canvas || !_srmStrokes.length) return;
  const area = canvas.parentElement;
  const maxW = (area.clientWidth || 500) - 24;
  const maxH = (area.clientHeight || 400) - 24;
  const sc = Math.min(maxW / _srmCW, maxH / _srmCH, 2.5);
  canvas.width  = Math.round(_srmCW * sc);
  canvas.height = Math.round(_srmCH * sc);
  canvas._sc = sc;

  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, canvas.width, canvas.height);

  const selSet = (_srmSelId && _srmSelId !== '__bg__')
    ? new Set(_srmAssigns.filter(a => a.objectId === _srmSelId).map(a => a.strokeId))
    : null;

  for (const stroke of _srmStrokes) {
    const a   = _srmAssigns.find(a => a.strokeId === stroke.id);
    const obj = a ? _srmObjs.find(o => o.id === a.objectId) : null;
    const color = obj ? obj.color : '#CCCCCC';
    let alpha = 1, lw = 2;

    if (_srmSelId === '__bg__') {
      alpha = !obj ? 1 : 0.1;
      lw    = !obj ? 2.5 : 1.5;
    } else if (_srmSelId) {
      const inSel = selSet && selSet.has(stroke.id);
      alpha = inSel ? 1 : 0.11;
      lw    = inSel ? 2.5 : 1.5;
    }

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.lineWidth = lw; ctx.strokeStyle = color;
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.stroke(new Path2D(stroke.d.replace(/(-?[\d]*\.?[\d]+)/g, n => +(+n*sc).toFixed(3))));
    ctx.restore();
  }
}

// Canvas click → toggle stroke
document.getElementById('srmCanvas').addEventListener('click', e => {
  if (!_srmSelId || !_srmStrokes.length) return;
  const canvas = e.currentTarget;
  const r = canvas.getBoundingClientRect();
  const px = (e.clientX - r.left) * canvas.width / r.width;
  const py = (e.clientY - r.top)  * canvas.height / r.height;
  const sc = canvas._sc || 1;
  const oc = new OffscreenCanvas(canvas.width, canvas.height);
  const oc2 = oc.getContext('2d');
  for (const stroke of [..._srmStrokes].reverse()) {
    oc2.clearRect(0, 0, canvas.width, canvas.height);
    oc2.lineWidth = 9;
    oc2.stroke(new Path2D(stroke.d.replace(/(-?[\d]*\.?[\d]+)/g, n => +(+n*sc).toFixed(3))));
    try {
      const px2 = Math.round(Math.max(0, Math.min(px, canvas.width-1)));
      const py2 = Math.round(Math.max(0, Math.min(py, canvas.height-1)));
      if (oc2.getImageData(px2, py2, 1, 1).data[3] > 30) {
        _srmToggle(stroke.id); return;
      }
    } catch(_) {}
  }
});

function _srmToggle(sid) {
  const idx = _srmAssigns.findIndex(a => a.strokeId === sid);
  if (_srmSelId === '__bg__') {
    if (idx >= 0) { _srmAssigns.splice(idx, 1); toast(`Stroke ${sid} → background`); }
  } else {
    if (idx >= 0 && _srmAssigns[idx].objectId === _srmSelId) {
      _srmAssigns.splice(idx, 1); toast(`Stroke ${sid} → background`);
    } else {
      if (idx >= 0) _srmAssigns.splice(idx, 1);
      _srmAssigns.push({ id: uid(), strokeId: sid, objectId: _srmSelId });
      toast(`Stroke ${sid} → ${_srmObjs.find(o=>o.id===_srmSelId)?.name||'?'}`);
    }
  }
  _srmRender();
}

// Resize: redraw canvas when modal area resizes
new ResizeObserver(() => {
  if (document.getElementById('segReviewOverlay').classList.contains('show')) _srmDrawCanvas();
}).observe(document.querySelector('.srm-canvas-area') || document.body);

/* Variant list */
function renderVariantBar(){ renderPList(); }
async function switchVariant(pid){
  if(!cur||pid===curPromptId) return;
  curPromptId=pid;toast(`Loading variant: ${curVariants.find(v=>v.id===pid)?.label||pid}…`);
  try{const resp=await fetch(`/api/load_variant?sketch_name=${encodeURIComponent(cur.name)}&prompt_id=${encodeURIComponent(pid)}`);const data=await resp.json();if(!resp.ok) throw new Error(data.detail||'load_variant failed');await _applyVariantData(data.parsed_data);}catch(err){toast(`Switch variant failed: ${err.message}`);}
  renderVariantBar();renderObjList();renderPList();renderSGrid();renderTF();redraw();
}
async function _applyVariantData(pd){
  if(!cur) return;
  const oldAs=await dbA('assignments','sketchId',cur.id);for(const a of oldAs) await dbD('assignments',a.id);
  const oldTs=await dbA('trajectories','sketchId',cur.id);for(const t of oldTs) await dbD('trajectories',t.id);
  const oldPs=await dbA('prompts','sketchId',cur.id);for(const p of oldPs) await dbD('prompts',p.id);
  assigns=[];objects=[];allTrajs=[];trajs=[];prompts=[];
  const o2id={};let ci=0;
  for(const{name}of(pd.objects||[])){const oid='obj_'+uid();o2id[name.toLowerCase()]=oid;await dbP('assignments',{id:'meta_'+oid,sketchId:cur.id,_type:'ometa',objectId:oid,name,color:COLS[ci++%COLS.length],isBackground:false});objects.push({id:oid,name,color:COLS[(ci-1)%COLS.length],isBackground:false,sketchId:cur.id});}
  for(const[name,ids]of Object.entries(pd.assignments||{})){const oid=o2id[(name||"").toLowerCase()];if(!oid) continue;for(const sid2 of ids){const na={id:uid(),sketchId:cur.id,strokeId:sid2,objectId:oid};await dbP('assignments',na);assigns.push(na);}}
  const defVar='var_'+uid();await dbP('variations',{id:defVar,sketchId:cur.id,name:'default'});curVarId=defVar;
  for(const[name,rawF]of Object.entries(pd.trajectories||{})){const oid=o2id[(name||"").toLowerCase()];if(!oid) continue;const frames=(rawF||[]).map((f,i)=>({w:(f.w??0)*TRAJ_SCALE,h:(f.h??0)*TRAJ_SCALE,cx:((f.cx??((f.x??0)+(f.w??0)/2))*TRAJ_SCALE),cy:((f.cy??((f.y??0)+(f.h??0)/2))*TRAJ_SCALE),frame:f.frame??i,x:0,y:0})).map(f=>({...f,x:f.cx-f.w/2,y:f.cy-f.h/2}));const nt={id:uid(),sketchId:cur.id,varId:defVar,objectId:oid,objectName:name,frames};await dbP('trajectories',nt);allTrajs.push(nt);}
  trajs=allTrajs.filter(t=>t.varId===defVar);
  for(const p of(pd.prompts||[])){const oids=(p.names||[]).map(n=>o2id[(n||"").toLowerCase()]).filter(Boolean);const np={id:uid(),sketchId:cur.id,type:p.type,text:p.text,objectIds:oids};await dbP('prompts',np);prompts.push(np);}
  totalF=pd.totalFrames||20;document.getElementById('fs').max=totalF-1;buildTicks();
}
async function deleteVariant(pid){
  if(curVariants.length<=1){toast('Cannot delete the only variant');return;}
  if(!confirm(translateUiString(`Delete variant "${curVariants.find(v=>v.id===pid)?.label}"?`))) return;
  try{const resp=await fetch(`/api/delete_variant?sketch_name=${encodeURIComponent(cur.name)}&prompt_id=${encodeURIComponent(pid)}`,{method:'DELETE'});const data=await resp.json();if(!resp.ok) throw new Error(data.detail||'delete failed');curVariants=data.variants;if(curPromptId===pid){curPromptId=curVariants[0]?.id||null;if(curPromptId) await switchVariant(curPromptId);}renderVariantBar();toast('Variant deleted');}catch(err){toast(`Delete failed: ${err.message}`);}
}

/* Drawing canvas */
let drawCtx=null,drawing=false,drawTool='pen';
function initDrawCanvas(){const c=document.getElementById('drawCanvas');drawCtx=c.getContext('2d');drawCtx.fillStyle='#fff';drawCtx.fillRect(0,0,c.width,c.height);drawCtx.lineCap='round';drawCtx.lineJoin='round';c.addEventListener('pointerdown',e=>{drawing=true;c.setPointerCapture(e.pointerId);const{x,y}=drawXY(e,c);drawCtx.beginPath();drawCtx.moveTo(x,y);});c.addEventListener('pointermove',e=>{if(!drawing) return;const{x,y}=drawXY(e,c);const sz=+document.getElementById('brushSize').value;if(drawTool==='pen'){drawCtx.globalCompositeOperation='source-over';drawCtx.strokeStyle='#222';drawCtx.lineWidth=sz;}else{drawCtx.globalCompositeOperation='destination-out';drawCtx.lineWidth=sz*3;}drawCtx.lineTo(x,y);drawCtx.stroke();drawCtx.beginPath();drawCtx.moveTo(x,y);});c.addEventListener('pointerup',()=>{drawing=false;drawCtx.globalCompositeOperation='source-over';});c.addEventListener('pointercancel',()=>{drawing=false;drawCtx.globalCompositeOperation='source-over';});}
function drawXY(e,c){const r=c.getBoundingClientRect();return{x:(e.clientX-r.left)*c.width/r.width,y:(e.clientY-r.top)*c.height/r.height};}
function setDrawTool(t){drawTool=t;document.getElementById('toolPen').classList.toggle('act',t==='pen');document.getElementById('toolErase').classList.toggle('act',t==='erase');}
function clearDrawCanvas(){if(!drawCtx) return;const c=document.getElementById('drawCanvas');drawCtx.clearRect(0,0,c.width,c.height);drawCtx.fillStyle='#fff';drawCtx.fillRect(0,0,c.width,c.height);}
document.getElementById('brushSize').addEventListener('input',e=>document.getElementById('brushSizeVal').textContent=e.target.value);

/* Create modal */
function showCreateModal(){document.getElementById('createModal').classList.add('show');setTimeout(()=>document.getElementById('newSketchName').focus(),80);}
function hideCreateModal(){document.getElementById('createModal').classList.remove('show');}
document.getElementById('newSketchName').addEventListener('keydown',e=>{if(e.key==='Enter') confirmCreateSketch();});
function confirmCreateSketch(){const name=document.getElementById('newSketchName').value.trim().replace(/\s+/g,'_');if(!name||!/^[A-Za-z0-9_-]+$/.test(name)){toast('Invalid name');return;}pendingNewSketchName=name;hideCreateModal();showDrawCanvas();}
function showDrawCanvas(){document.getElementById('drawArea').classList.add('show');document.getElementById('canvasArea').style.display='none';setStep('draw');if(!drawCtx) initDrawCanvas();else clearDrawCanvas();toast(`Drawing canvas ready for "${pendingNewSketchName}"`);}
function showEmptyCanvas(){
  document.getElementById('drawArea').classList.remove('show');
  const area=document.getElementById('canvasArea'); if(area) area.style.display='flex';
  document.getElementById('canvasEmpty')?.removeAttribute('hidden');
  const wrap=document.querySelector('.canvas-wrap'); if(wrap) wrap.style.display='none';
  const viewport=document.getElementById('canvasViewport');if(viewport) viewport.style.display='none';
}
function showMainCanvas(){
  document.getElementById('drawArea').classList.remove('show');
  document.getElementById('canvasArea').style.display='flex';
  document.getElementById('canvasEmpty')?.setAttribute('hidden','');
  const wrap=document.querySelector('.canvas-wrap'); if(wrap) wrap.style.display='';
  const viewport=document.getElementById('canvasViewport');if(viewport) viewport.style.display='grid';
}
function _updateZoomControls(){
  const label=document.getElementById('zoomLevelBtn');
  const out=document.getElementById('zoomOutBtn');
  const inc=document.getElementById('zoomInBtn');
  if(label) label.textContent=`${Math.round(canvasZoom*100)}%`;
  if(out) out.disabled=canvasZoom<=.5;
  if(inc) inc.disabled=canvasZoom>=2.5;
}
function _sizeCanvasForZoom(cW,cH,preserveCenter=true){
  const c=document.getElementById('mc'),viewport=document.getElementById('canvasViewport');
  if(!c||!c._baseSc) return;
  const centerX=viewport?(viewport.scrollLeft+viewport.clientWidth/2)/Math.max(viewport.scrollWidth,1):.5;
  const centerY=viewport?(viewport.scrollTop+viewport.clientHeight/2)/Math.max(viewport.scrollHeight,1):.5;
  c._sc=c._baseSc*canvasZoom;
  c.width=Math.max(1,Math.round(cW*c._sc));
  c.height=Math.max(1,Math.round(cH*c._sc));
  _updateZoomControls();
  redraw();
  if(viewport&&preserveCenter) requestAnimationFrame(()=>{
    viewport.scrollLeft=centerX*viewport.scrollWidth-viewport.clientWidth/2;
    viewport.scrollTop=centerY*viewport.scrollHeight-viewport.clientHeight/2;
  });
}
function fitCanvasToSketch(cW,cH){
  const viewport=document.getElementById('canvasViewport')||document.getElementById('canvasArea');
  const rect=viewport.getBoundingClientRect();
  if(rect.width<=0||rect.height<=0||cW<=0||cH<=0) return;
  const maxW=Math.max(rect.width-44,1),maxH=Math.max(rect.height-44,1);
  const c=document.getElementById('mc');
  c._baseSc=Math.max(.01,Math.min(maxW/cW,maxH/cH,2));
  _sizeCanvasForZoom(cW,cH,true);
}
let _canvasResizeFrame=0;
function scheduleCanvasRefit(){
  cancelAnimationFrame(_canvasResizeFrame);
  _canvasResizeFrame=requestAnimationFrame(()=>{
    _canvasResizeFrame=0;
    if(!cur) return;
    const viewport=document.getElementById('canvasViewport')||document.getElementById('canvasArea');
    if(!viewport||viewport.getBoundingClientRect().width<=0||viewport.getBoundingClientRect().height<=0) return;
    fitCanvasToSketch(cur.canvasW,cur.canvasH);
  });
}
const _canvasViewport=document.getElementById('canvasViewport');
if(_canvasViewport&&typeof ResizeObserver!=='undefined'){
  new ResizeObserver(scheduleCanvasRefit).observe(_canvasViewport);
}
window.addEventListener('resize',scheduleCanvasRefit);
function setCanvasZoom(value){
  if(!cur) return;
  const next=Math.max(.5,Math.min(2.5,Math.round(value*100)/100));
  if(next===canvasZoom) return;
  canvasZoom=next;
  _sizeCanvasForZoom(cur.canvasW,cur.canvasH,true);
}
function adjustCanvasZoom(delta){setCanvasZoom(canvasZoom+delta);}
function resetCanvasZoom(){setCanvasZoom(1);}
document.getElementById('canvasViewport')?.addEventListener('wheel',e=>{
  if(!(e.ctrlKey||e.metaKey)||!['segment','traj'].includes(document.body.dataset.stage)) return;
  e.preventDefault();
  setCanvasZoom(canvasZoom+(e.deltaY<0 ? .1 : -.1));
},{passive:false});

/* CLIPasso */
async function runCLIPasso(){
  if(!pendingNewSketchName){toast('Set sketch name first');return;}
  const b64=document.getElementById('drawCanvas').toDataURL('image/png');
  const numStrokes=+document.getElementById('numStrokes').value||16;
  const overlay=document.getElementById('clipassoOverlay');overlay.classList.add('show');
  const convertBtn=document.getElementById('convertSvgBtn');if(convertBtn) convertBtn.disabled=true;
  let fake=0;const fi=setInterval(()=>{fake=Math.min(fake+.5,90);document.getElementById('clipBar').style.width=fake+'%';},1000);
  try{const resp=await fetch('/api/create_sketch',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:pendingNewSketchName,image_b64:b64,num_strokes:numStrokes})});const data=await resp.json();if(!resp.ok) throw new Error(data.detail||'CLIPasso failed');document.getElementById('clipBar').style.width='100%';await new Promise(r=>setTimeout(r,400));await _initSketchFromServer(data,'processed');_activePreName=data.sketch_name;sketchConfirmed=true;highestStepReached=1;showMainCanvas();renderCaptionPanel('');goStep('sketch');toast(`CLIPasso done · ${data.parsed_data.strokes.length} strokes`);loadPreprocessed();}catch(err){toast(`CLIPasso failed: ${err.message}`);}
  finally{clearInterval(fi);overlay.classList.remove('show');document.getElementById('clipBar').style.width='0%';if(convertBtn) convertBtn.disabled=false;}
}

/* AI pipeline */
let progInterval = null;
let currentProg = 0;
let targetProg = 0;

function setProgress(pct, lbl) {
  const t = document.getElementById('progTrack');
  const f = document.getElementById('progFill');
  
  // Nếu pct < 0 thì reset và ẩn thanh progress
  if (pct < 0) {
    clearInterval(progInterval);
    t.style.display = 'none';
    f.style.width = '0%';
    currentProg = 0;
    targetProg = 0;
    return;
  }
  
  t.style.display = 'block';
  targetProg = pct;
  
  clearInterval(progInterval);
  progInterval = setInterval(() => {
    // Nếu tiến trình thực tế nhỏ hơn mục tiêu -> tăng nhanh về mục tiêu
    if (currentProg < targetProg) {
      currentProg += (targetProg - currentProg) * 0.15 + 0.5;
      if (currentProg > targetProg) currentProg = targetProg;
    } 
    // Nếu đã tới mục tiêu nhưng API vẫn đang xử lý -> nhích lên siêu chậm tạo cảm giác đang load
    else if (currentProg < 95) {
      currentProg += 0.04; 
    }
    
    f.style.width = currentProg + '%';
    
    // Dừng logic update nếu đã chạm đỉnh 100%
    if (currentProg >= 100) clearInterval(progInterval);
  }, 50);
}

// Bỏ trống logic thay đổi UI của hàm này do ta đã ẩn badge bằng CSS,
// giữ nguyên vỏ hàm để code ở dưới gọi không bị báo lỗi "undefined function".
function setAIBadge(s) {}
let objReviewResolve=null;
function addObjectReviewRow(name=''){const body=document.getElementById('objReviewBody');const row=document.createElement('tr');const idx=body.children.length+1;row.innerHTML=`<td class="obj-review-idx">${idx}</td><td><input type="text" value="${String(name).replace(/"/g,'&quot;')}" placeholder="object name"></td><td><button class="obj-review-del" onclick="removeObjectReviewRow(this)" title="Delete" style="display:flex;align-items:center;justify-content:center;padding:6px;margin:0 auto"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/></svg></button></td>`;body.appendChild(row);}
function removeObjectReviewRow(btn){const row=btn.closest('tr');if(row) row.remove();const rows=[...document.querySelectorAll('#objReviewBody tr')];rows.forEach((r,i)=>{const c=r.querySelector('.obj-review-idx');if(c) c.textContent=String(i+1);});}
function _collectReviewedObjects(){const rows=[...document.querySelectorAll('#objReviewBody input')];const objects=[];for(const input of rows){const name=(input.value||'').trim();if(!name) continue;objects.push(name);}return objects;}
function openObjectReviewModal(initialObjects=[]){const body=document.getElementById('objReviewBody');body.innerHTML='';const names=Array.isArray(initialObjects)&&initialObjects.length?initialObjects:['object'];names.forEach(n=>addObjectReviewRow(n));document.getElementById('objReviewModal').classList.add('show');return new Promise(resolve=>{objReviewResolve=resolve;});}
function cancelObjectReview(){document.getElementById('objReviewModal').classList.remove('show');if(objReviewResolve){const resolve=objReviewResolve;objReviewResolve=null;resolve(null);}}
function acceptObjectReview(){const objects=_collectReviewedObjects();if(!objects.length){toast('Add at least one object');return;}document.getElementById('objReviewModal').classList.remove('show');if(objReviewResolve){const resolve=objReviewResolve;objReviewResolve=null;resolve(objects);}}

async function runAIPipeline(){
  if(!cur){toast('Load a sketch first');return;}
  const prompt=document.getElementById('aiPrompt').value.trim();
  if(!prompt){toast('Enter a motion description');return;}
  const btn=document.getElementById('runAiBtn');
  if(btn) btn.disabled=true;
  setAIBadge('run');setProgress(10,'Sending to Gemini…');
  try{
    setProgress(20,'Generating decomposition…');
    const fd1=new FormData();fd1.append('sketch_name',cur.name);fd1.append('prompt',prompt);
    const r1=await fetch('/api/gen_decomp',{method:'POST',body:fd1});
    const d1=await r1.json();if(!r1.ok) throw new Error(d1.detail||'Decomp failed');
    const pid=d1.prompt_id;curVariants=d1.variants;curPromptId=pid;

    setProgress(30,'Waiting for object confirmation…');
    const reviewedObjects=await openObjectReviewModal(d1.objects||[]);
    if(!reviewedObjects) throw new Error('Object review canceled');

    const segPromptInput=document.getElementById('segPrompt');
    if(segPromptInput) segPromptInput.value=reviewedObjects.join(', ');

    setProgress(42,'Saving reviewed objects…');
    const rEdit=await fetch('/api/update_decomp_objects',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sketch_name:cur.name,prompt_id:pid,objects:reviewedObjects})});
    const dEdit=await rEdit.json();if(!rEdit.ok) throw new Error(dEdit.detail||'Failed to update objects');

    setProgress(52,'Running Grounded-SAM…');
    const fd2=new FormData();fd2.append('sketch_name',cur.name);fd2.append('prompt_id',pid);
    const r2=await fetch('/api/gen_bbox_semantic',{method:'POST',body:fd2});
    const d2=await r2.json();if(!r2.ok) throw new Error(d2.detail||'SAM failed');

    setProgress(75,'Applying segmentation…');

    // ── Objects verification checkpoint (inline bar) ──
    let d2cur=d2, objRegens=0, acceptedSemantic=null, editTakeover=false;
    while(true){
      await _applyProposedSegmentation(d2cur);
      switchRP('objects'); setStep('segment'); redraw();
      setProgress(82,'Awaiting your review…');
      const decision=await openVerifyBar('objects',{regenCount:objRegens});
      if(decision==='accept'){ acceptedSemantic=_semanticSnapshot(); _settleProposed(); break; }
      if(decision==='edit'){ _settleProposed(); switchRP('strokes'); setTool('assign'); editTakeover=true; break; }
      if(decision && decision.regenerate!==undefined){
        objRegens++;
        setProgress(55,'Regenerating segmentation…');
        const fdR=new FormData(); fdR.append('sketch_name',cur.name); fdR.append('prompt_id',pid);
        if(decision.regenerate) fdR.append('feedback',decision.regenerate);
        const rR=await fetch('/api/gen_bbox_semantic',{method:'POST',body:fdR});
        d2cur=await rR.json(); if(!rR.ok) throw new Error(d2cur.detail||'Regenerate failed');
        continue;
      }
      break;
    }
    if(editTakeover){
      await _mergeAISegmentation({objects:[],assignments:{},prompts:dEdit.prompts||d1.prompts||[]});
      setProgress(-1);setAIBadge('idle');
      toast('Manual edit — assign strokes, then use the Trajectory tab');
      return;
    }

    setProgress(88,'Saving segmentation…');
    const semSave=await fetch('/api/save_semantic',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sketch_name:cur.name,prompt_id:pid,semantic:acceptedSemantic})});
    const semData=await semSave.json();if(!semSave.ok) throw new Error(semData.detail||'Failed to save semantic');
    setProgress(94,'Generating trajectories…');setAIBadge('run');

    // ── Trajectory generation + verification checkpoint ──
    let trajRegens=0, trajFeedback='';
    while(true){
      const fd3=new FormData();fd3.append('sketch_name',cur.name);fd3.append('prompt_id',pid);fd3.append('animation_instruction',prompt);
      if(trajRegens>0 && trajFeedback) fd3.append('feedback',trajFeedback);
      const r3=await fetch('/api/gen_traj',{method:'POST',body:fd3});
      const d3=await r3.json();if(!r3.ok) throw new Error(d3.detail||'gen_traj failed');

      const defVar=curVarId||'default';
      for(const[name,rawFrames]of Object.entries(d3.trajectories||{})){
        const obj=objects.find(o=>o.name.toLowerCase()===name.toLowerCase());if(!obj) continue;
        const oldT=allTrajs.find(t=>t.objectId===obj.id&&t.varId===defVar);
        if(oldT){await dbD('trajectories',oldT.id);allTrajs=allTrajs.filter(t=>t.id!==oldT.id);}
        const frames=(rawFrames||[]).map((f,i)=>({w:(f.w||30)*TRAJ_SCALE,h:(f.h||30)*TRAJ_SCALE,cx:(f.cx||0)*TRAJ_SCALE,cy:(f.cy||0)*TRAJ_SCALE,frame:f.frame??i,x:0,y:0})).map(f=>({...f,x:f.cx-f.w/2,y:f.cy-f.h/2}));
        const nt={id:uid(),sketchId:cur.id,varId:defVar,objectId:obj.id,objectName:name,frames,_proposed:true};
        await dbP('trajectories',nt);allTrajs.push(nt);
      }
      trajs=curVarId?allTrajs.filter(t=>t.varId===curVarId):allTrajs;
      totalF=d3.total_frames||20;document.getElementById('fs').max=totalF-1;buildTicks();
      setStep('traj');switchRP('trajectory');setTool('traj');renderVariantBar();renderTF();redraw();

      setProgress(96,'Awaiting trajectory review…');
      const td=await openVerifyBar('trajectory',{regenCount:trajRegens});
      if(td==='accept'){ _settleProposed(); break; }
      if(td==='edit'){ _settleProposed(); toast('Drag the waypoints to adjust the path'); break; }
      if(td && td.regenerate!==undefined){
        trajRegens++; trajFeedback=td.regenerate;
        for(const t of allTrajs.filter(t=>t._proposed)){ try{ await dbD('trajectories',t.id); }catch{} }
        allTrajs=allTrajs.filter(t=>!t._proposed); trajs=trajs.filter(t=>!t._proposed);
        setProgress(94,'Regenerating trajectories…');
        continue;
      }
      break;
    }

    setProgress(100,'Complete ✓');setAIBadge('done');
    toast('Trajectory ready — continue to Render when you are done');
    setTimeout(()=>{setProgress(-1);setAIBadge('idle');},3000);
  }catch(err){
    setProgress(-1);setAIBadge('idle');toast(`Pipeline failed: ${err.message}`);
  }finally{if(btn) btn.disabled=false;if(_verifyResolve){_verifyResolve=null;_closeVerifyBar();}}
}

async function _mergeAISegmentation(pd){
  if(!cur) return;
  for(const obj of(pd.objects||[])){
    const name=typeof obj==='string'?obj:obj.name;
    const oid='obj_'+uid();const color=COLS[objects.length%COLS.length];
    await dbP('assignments',{id:'meta_'+oid,sketchId:cur.id,_type:'ometa',objectId:oid,name,color,isBackground:false});
    objects.push({id:oid,name,color,isBackground:false,sketchId:cur.id});
  }
  for(const[name,strokeIds]of Object.entries(pd.assignments||{})){
    const obj=objects.find(o=>o.name.toLowerCase()===name.toLowerCase());if(!obj) continue;
    for(const sid of strokeIds){const prev=assigns.find(a=>a.strokeId===sid);if(prev){await dbD('assignments',prev.id);assigns=assigns.filter(a=>a.id!==prev.id);}const na={id:uid(),sketchId:cur.id,strokeId:sid,objectId:obj.id};await dbP('assignments',na);assigns.push(na);}
  }
  for(const p of prompts.filter(p=>p._ai)) await dbD('prompts',p.id);
  prompts=prompts.filter(p=>!p._ai);
  for(const p of(pd.prompts||[])){const oids=(p.names||[]).map(n=>objects.find(o=>o.name.toLowerCase()===n.toLowerCase())?.id).filter(Boolean);const np={id:uid(),sketchId:cur.id,type:p.type,text:p.text,objectIds:oids,_ai:true};await dbP('prompts',np);prompts.push(np);}
  renderObjList();renderPList();renderSGrid();redraw();
}

let pendingGenTrajInstruction = "";

function openGenTrajOptionsModal(instruction) {
  pendingGenTrajInstruction = instruction;
  const selectEl = document.getElementById('gtoVariantSelect');
  const fallbackDiv = document.getElementById('gtoFallbackOption');
  
  selectEl.innerHTML = '';
  let showFallback = false;
  
  if (curVariants && curVariants.length > 0) {
    curVariants.forEach(v => {
       const opt = document.createElement('option');
       opt.value = v.id;
       opt.textContent = `${v.id} - ${v.label}`;
       selectEl.appendChild(opt);
    });
    showFallback = true;
  }
  
  const opt = document.createElement('option');
  opt.value = '__root__';
  opt.textContent = `Root Directory (Fallback)`;
  selectEl.appendChild(opt);
  showFallback = true;
  
  fallbackDiv.style.display = showFallback ? 'block' : 'none';
  document.getElementById('genTrajOptionsModal').classList.add('show');
}

function closeGenTrajOptionsModal() {
  document.getElementById('genTrajOptionsModal').classList.remove('show');
}

async function chooseGenTrajOption(choice) {
  closeGenTrajOptionsModal();
  if (choice === 'pipeline') {
     document.getElementById('aiPrompt').value = pendingGenTrajInstruction;
     runAIPipeline();
  } else if (choice === 'fallback') {
     const fallbackId = document.getElementById('gtoVariantSelect').value;
     await _executeGenTraj(pendingGenTrajInstruction, '__new__', fallbackId);
  }
}

async function genTraj(){
  if(!cur){toast('Load a sketch first');return;}
  const animInstruction=document.getElementById('aiPrompt').value.trim();
  if(!animInstruction){toast('Enter a motion description');return;}
  if(!curPromptId){
     openGenTrajOptionsModal(animInstruction);
     return;
  }
  await _executeGenTraj(animInstruction, curPromptId, '');
}

async function _executeGenTraj(animInstruction, targetPromptId, fallbackPromptId) {
  setAIBadge('run');
  setProgress(10,'Sending to Gemini for trajectories…');
  try {
    const fd = new FormData();
    fd.append('sketch_name', cur.name);
    fd.append('prompt_id', targetPromptId);
    fd.append('animation_instruction', animInstruction);
    if (fallbackPromptId) fd.append('fallback_prompt_id', fallbackPromptId);

    const resp = await fetch('/api/gen_traj', { method:'POST', body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'gen_traj failed');

    const previewPromptId = data.prompt_id || targetPromptId || curPromptId || 'default';

    if (Array.isArray(data.variants) && data.variants.length > 0) {
      curVariants = data.variants;
      await switchVariant(data.prompt_id);
      toast('New variant created with trajectories');
    } else {
      setProgress(85, 'Applying trajectories…');
      const defVar = curVarId || 'default';

      for (const [name, rawFrames] of Object.entries(data.trajectories || {})) {
        const obj = objects.find(o => o.name.toLowerCase() === name.toLowerCase());
        if (!obj) continue;

        const oldT = allTrajs.find(t => t.objectId === obj.id && t.varId === defVar);
        if (oldT) {
          await dbD('trajectories', oldT.id);
          allTrajs = allTrajs.filter(t => t.id !== oldT.id);
        }

        const frames = (rawFrames || [])
          .map((f, i) => ({
            w: (f.w || 30) * TRAJ_SCALE,
            h: (f.h || 30) * TRAJ_SCALE,
            cx: (f.cx || 0) * TRAJ_SCALE,
            cy: (f.cy || 0) * TRAJ_SCALE,
            frame: f.frame ?? i,
            x: 0,
            y: 0,
          }))
          .map(f => ({ ...f, x: f.cx - f.w / 2, y: f.cy - f.h / 2 }));

        const nt = {
          id: uid(),
          sketchId: cur.id,
          varId: defVar,
          objectId: obj.id,
          objectName: name,
          frames,
        };
        await dbP('trajectories', nt);
        allTrajs.push(nt);
      }

      trajs = curVarId ? allTrajs.filter(t => t.varId === curVarId) : allTrajs;
      totalF = data.total_frames || 20;
      document.getElementById('fs').max = totalF - 1;
      buildTicks();
      toast(`✓ ${Object.keys(data.trajectories).length} trajectories generated`);
    }

    setProgress(100,'Trajectories ready ✓');
    setAIBadge('done');
    setStep('traj');
    switchRP('trajectory');
    setTool('traj');
    renderTF();
    redraw();
    setTimeout(() => { setProgress(-1); setAIBadge('idle'); }, 3000);
    await showPreviewModal(cur.name, previewPromptId, animInstruction);
  } catch(err) {
    setProgress(-1);
    setAIBadge('idle');
    if (err.message.includes('bbox.txt') && err.message.includes('not found')) {
      toast('No segmentation found. Please choose a fallback or run AI.');
      openGenTrajOptionsModal(animInstruction, targetPromptId);
      return;
    }
    toast(`gen_traj failed: ${err.message}`);
  }
  renderTF();
  redraw();
}

let tpSketchName = "";
let tpPromptId = "";
let tpAnimInstr = "";

async function showPreviewModal(sketch_name, prompt_id, anim_instr) {
  tpSketchName = sketch_name;
  tpPromptId = prompt_id;
  tpAnimInstr = anim_instr;
  
  document.getElementById('trajPreviewModal').classList.add('show');
  document.getElementById('tpContent').style.display = 'none';
  document.getElementById('tpSpinner').style.display = 'block';
  document.getElementById('tpSpinnerText').textContent = 'Generating animation preview (this might take a minute)...';
  document.getElementById('tpAcceptBtn').disabled = true;
  document.getElementById('tpGif').src = '';
  
  try {
    const fd = new FormData();
    fd.append('sketch_name', sketch_name);
    fd.append('prompt_id', prompt_id);
    
    const resp = await fetch('/api/preview_traj', { method: 'POST', body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Preview generation failed');
    
    document.getElementById('tpGif').src = data.url + '?t=' + Date.now();
    document.getElementById('tpSpinner').style.display = 'none';
    document.getElementById('tpContent').style.display = 'block';
    document.getElementById('tpAcceptBtn').disabled = false;
  } catch (err) {
    document.getElementById('tpSpinnerText').textContent = `Preview error: ${err.message}`;
  }
}

function closePreviewModal() {
  document.getElementById('trajPreviewModal').classList.remove('show');
}

function acceptPreview() {
  document.getElementById('trajPreviewModal').classList.remove('show');
  saveAll();
}

async function recomputeBbox(opts={}){const{silent=false}=opts;if(!cur){if(!silent) toast('Load sketch first');return false;}const semantic={};for(const obj of objects){const ids=assigns.filter(a=>a.objectId===obj.id).map(a=>a.strokeId);if(ids.length) semantic[obj.name]=ids;}try{const pid=(typeof curPromptId==='string'&&/^[A-Za-z0-9_-]+$/.test(curPromptId))?curPromptId:'default';const resp=await fetch('/api/save_semantic',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sketch_name:cur.name,prompt_id:pid,semantic})});const data=await resp.json();if(!resp.ok) throw new Error(data.detail||'Failed');if(!silent) toast('Saved semantic + bbox');return true;}catch(err){if(!silent) toast(`Recompute failed: ${err.message}`);return false;}}
async function saveStrokeAssignments(){if(!cur){toast('Load sketch first');return;}if(!curPromptId){toast('Run segmentation first');return;}await recomputeBbox();}

/* Sketch Picker */
let _activePreName=null;
let _allFolders=[];   // full /api/processed_folders result

// The sketch library is backed by data/processed. Controlled fixtures are still used
// by the study/AUTO flow after a compatible sketch has been selected, but they no
// longer limit which processed datasets are visible in Stage 1.
function _poolFolders(){
  return _allFolders;
}

// items kept as the argument for backwards-compat with existing callers
function renderPreFolderList(items){
  if(Array.isArray(items)&&items.length) _allFolders = items;
  renderSketchPicker();
}
function renderSketchPicker(opts={}){
  const g=document.getElementById('preGallery'); if(!g) return;
  const badge=document.getElementById('preBadge');
  const title=document.getElementById('pickerTitle');
  if(lockedSketch || opts.locked){
    const name = lockedSketch || opts.locked;
    g.classList.add('locked');
    if(title) title.textContent='Assigned Sketch';
    if(badge) badge.textContent='1';
    g.innerHTML = _spCard({name, thumbnail_path:`/omniscribble_processed/${name}/${name}.png`}, true);
    return;
  }
  g.classList.remove('locked');
  g.classList.toggle('has-selection', !!_activePreName);
  if(title) title.textContent='Processed datasets';
  const list=_poolFolders();
  if(badge) badge.textContent=list.length;
  g.innerHTML = list.length ? list.map(it=>_spCard(it,false)).join('') : '<div class="pre-empty">No processed datasets found</div>';
}
function escapeHtml(v){return String(v??'').replace(/[&<>'"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));}
function _spCard(it, locked){
  const isAct = it.name===_activePreName;
  const safeName=escapeHtml(it.name), safePath=escapeHtml(it.thumbnail_path||'');
  const thumb = it.thumbnail_path
    ? `<img class="sp-thumb" src="${safePath}" alt="${safeName}" loading="lazy" onerror="this.replaceWith(Object.assign(document.createElement('div'),{className:'sp-thumb-ph',textContent:'no preview'}))">`
    : `<div class="sp-thumb-ph">no preview</div>`;
  const cls = `sp-card ${isAct?'act':''} ${locked?'locked-card':''}`;
  const click = locked ? '' : ` type="button" onclick="loadProcessedSketch(decodeURIComponent('${encodeURIComponent(it.name)}'))" aria-pressed="${isAct}"`;
  const tag = locked ? '<div class="sp-tasktag">Task</div>' : '';
  const el=locked?'div':'button';
  return `<${el} class="${cls}" id="pre-${safeName}"${click}>${tag}${thumb}<span class="sp-name" title="${safeName}">${safeName}</span></${el}>`;
}
async function loadPreprocessed(){
  const [processedResult]=await Promise.allSettled([
    fetch('/api/processed_folders').then(async r=>{if(!r.ok) throw new Error('Unavailable');return r.json();})
  ]);
  _allFolders=processedResult.status==='fulfilled'
    ? (processedResult.value.folders||[])
    : (Array.isArray(SERVER_PROCESSED_FOLDERS)?SERVER_PROCESSED_FOLDERS:[]);
  if(UI_TEST_MODE) _allFolders=_allFolders.filter(item=>item.name===UI_TEST.fixture);
  controlledFixtureCatalog=new Map();
  if(UI_TEST_MODE){
    controlledFixtureCatalog.set(UI_TEST.fixture,{
      name:UI_TEST.fixture,
      final_path:`/api/fixtures/${encodeURIComponent(UI_TEST.fixture)}/final`,
      available:true
    });
    if(Array.isArray(UI_TEST.suggestions)&&UI_TEST.suggestions.length){
      generatedMotionSuggestions.set(UI_TEST.fixture,UI_TEST.suggestions.slice(0,3));
    }
  }
  renderSketchPicker();
  updateCaptionCta();
}
function renderPreItem(it){ return _spCard(it,false); }  // legacy shim
async function deleteProcessedFolder(name){if(!confirm(translateUiString(`Delete folder "${name}" from data/processed?`))) return;try{const resp=await fetch(`/api/processed_delete?name=${encodeURIComponent(name)}`,{method:'DELETE'});const data=await resp.json();if(!resp.ok) throw new Error(data.detail||'Delete failed');if(_activePreName===name) _activePreName=null;toast(`Deleted "${name}"`);await loadPreprocessed();}catch(err){toast(`Delete failed: ${err.message}`);}}
let studySketchId=null;   // fixture id of the currently loaded study sketch
function _selectedSketchSource(name){
  const item=_poolFolders().find(x=>x.name===name);
  if(item?.thumbnail_path) return item.thumbnail_path;
  const folder=(window.OSStudy?.enabled&&OSStudy.fixtures)?OSStudy.processedFolderFor(name):name;
  return `/omniscribble_processed/${folder}/${folder}.png`;
}
function _motionSuggestions(name){
  const generated=generatedMotionSuggestions.get(name);
  if(generated?.length) return generated;
  const human=String(name||'sketch').replace(/[_-]+/g,' ').replace(/\b\w/g,c=>c.toUpperCase());
  const curated=window.getStudySuggestedCaptions?.(name)||[];
  const generic=[
    `${human} gently moves across the scene.`,
    `${human} comes to life with a playful looping motion.`,
    `A smooth motion carries ${human.toLowerCase()} from one side of the scene to the other.`
  ];
  return curated.length?[...new Set(curated)].slice(0,3):generic;
}
async function generateMotionSuggestions(name,{feedback='',force=false}={}){
  if(UI_TEST_MODE&&name===UI_TEST.fixture){
    const suggestions=(UI_TEST.suggestions||[]).slice(0,3);
    generatedMotionSuggestions.set(name,suggestions);
    if(_activePreName===name) renderCaptionPanel();
    return suggestions;
  }
  if(!name||(!force&&generatedMotionSuggestions.has(name))) return generatedMotionSuggestions.get(name)||[];
  if(motionSuggestionRequests.has(name)) return motionSuggestionRequests.get(name);
  const request=(async()=>{
    const response=await fetch('/api/auto/prompts',{
      method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sketch_name:name,feedback})
    });
    const data=await response.json().catch(()=>({}));
    if(!response.ok) throw new Error(data.detail||'Gemini prompt generation failed');
    const suggestions=(data.suggestions||[]).map(value=>String(value).trim()).filter(Boolean).slice(0,3);
    if(!suggestions.length) throw new Error('Gemini returned no motion suggestions');
    generatedMotionSuggestions.set(name,suggestions);
    if(_activePreName===name) renderCaptionPanel();
    return suggestions;
  })().catch(error=>{
    if(_activePreName===name){
      const wrap=document.getElementById('motionSuggestions');
      if(wrap) wrap.innerHTML=`<button type="button" class="motion-card" onclick="generateMotionSuggestions('${name}').catch(()=>{})"><span>Could not generate suggestions. Click to retry.</span></button>`;
      toast(error.message,{critical:true});
    }
    return [];
  }).finally(()=>motionSuggestionRequests.delete(name));
  motionSuggestionRequests.set(name,request);
  return request;
}
async function regenerateMotionSuggestions(){
  const name=_activePreName;if(!name) return;
  const feedback=(document.getElementById('promptRevisionFeedback')?.value||'').trim();
  const button=document.getElementById('promptRevisionButton');
  if(button){button.disabled=true;button.textContent='Revising suggestions…';}
  generatedMotionSuggestions.delete(name);
  const wrap=document.getElementById('motionSuggestions');
  if(wrap) wrap.innerHTML='<div class="motion-card" aria-busy="true"><span>Gemini is revising the motion prompts…</span></div>';
  await generateMotionSuggestions(name,{feedback,force:true});
  if(button){button.disabled=false;button.textContent='Ask AI to revise';}
}
function renderCaptionPanel(preferredCaption){
  if(!_activePreName) return;
  const thumb=document.getElementById('selectedSketchThumb');
  if(thumb) thumb.src=_selectedSketchSource(_activePreName);
  const nameEl=document.getElementById('selectedSketchName'); if(nameEl) nameEl.textContent=_activePreName;
  const prompt=document.getElementById('aiPrompt');
  if(prompt && preferredCaption!==undefined) prompt.value=preferredCaption||'';
  if(!generatedMotionSuggestions.has(_activePreName)){
    const wrap=document.getElementById('motionSuggestions');
    if(wrap) wrap.innerHTML='<div class="motion-card" aria-busy="true"><span>Gemini is analyzing the sketch and generating motion prompts…</span></div>';
    handleCaptionInput(false);
    void generateMotionSuggestions(_activePreName);
    return;
  }
  const suggestions=_motionSuggestions(_activePreName);
  const current=(prompt?.value||'').trim();
  selectedMotionIndex=suggestions.findIndex(s=>s===current);
  const wrap=document.getElementById('motionSuggestions');
  if(wrap) wrap.innerHTML=suggestions.map((text,i)=>`<button type="button" class="motion-card ${i===selectedMotionIndex?'selected':''}" aria-pressed="${i===selectedMotionIndex}" onclick="selectMotionSuggestion(${i})"><span>${escapeHtml(text)}</span></button>`).join('');
  handleCaptionInput(false);
}
function _updateWorkflowSummary(step){
  const stageCopy={
    segment:{number:3,title:'Objects'},
    traj:{number:4,title:'Trajectory'},
    anim:{number:5,title:'Render'}
  }[step]||{number:3,title:'Objects'};
  const name=_activePreName||cur?.name||'—';
  const caption=(document.getElementById('aiPrompt')?.value||'').trim();
  const stageEl=document.getElementById('summaryStage');
  const titleEl=document.getElementById('summaryPanelTitle');
  const thumbEl=document.getElementById('summarySketchThumb');
  const nameEl=document.getElementById('summarySketchName');
  const captionEl=document.getElementById('summaryCaption');
  if(stageEl) stageEl.textContent=`Stage ${stageCopy.number}`;
  if(titleEl) titleEl.textContent=stageCopy.title;
  if(thumbEl&&name!=='—') thumbEl.src=_selectedSketchSource(name);
  if(nameEl) nameEl.textContent=name;
  if(captionEl) captionEl.textContent=caption?`“${caption}”`:'—';
}
function selectMotionSuggestion(index){
  const suggestion=_motionSuggestions(_activePreName)[index]; if(!suggestion) return;
  selectedMotionIndex=index;
  const prompt=document.getElementById('aiPrompt'); if(prompt) prompt.value=suggestion;
  document.querySelectorAll('.motion-card').forEach((card,i)=>{
    const selected=i===index; card.classList.toggle('selected',selected); card.setAttribute('aria-pressed',String(selected));
  });
  handleCaptionInput(false);
}
function handleCaptionInput(clearSelection=true){
  const prompt=document.getElementById('aiPrompt');
  const value=(prompt?.value||'').trim();
  if(clearSelection){
    selectedMotionIndex=_motionSuggestions(_activePreName).findIndex(s=>s===value);
    document.querySelectorAll('.motion-card').forEach((card,i)=>{
      const selected=i===selectedMotionIndex; card.classList.toggle('selected',selected); card.setAttribute('aria-pressed',String(selected));
    });
  }
  updateCaptionCta();
  updateStageAvailability();
}

function updateCaptionCta(){
  const btn=document.getElementById('continueObjectsBtn');
  const message=document.getElementById('autoFixtureMessage');
  const revisionControls=document.getElementById('promptRevisionControls');
  if(!btn) return;
  const caption=(document.getElementById('aiPrompt')?.value||'').trim();
  const auto=authorMode==='auto'&&EXPERIMENT_CONTROLLED_MODE;
  if(revisionControls) revisionControls.hidden=!auto;
  btn.innerHTML=`${auto?'START AUTO WORKFLOW':'CONTINUE TO OBJECTS'} <span aria-hidden="true">→</span>`;
  let blocked=false, text='';
  if(auto&&_activePreName&&!generatedMotionSuggestions.has(_activePreName)) text='Gemini is preparing prompt suggestions…';
  btn.disabled=!caption||blocked||!!autoProcessingStage;
  if(message){message.textContent=text;message.hidden=!text;}
}
function confirmSketchSelection(){
  if(!cur||!_activePreName){toast('Select a sketch first',{critical:true});return;}
  sketchConfirmed=true;
  highestStepReached=Math.max(highestStepReached,1);
  renderCaptionPanel();
  updateStageAvailability();
  goStep('sketch');
  logEvent('sketch_confirmed',{name:_activePreName});
}
function continueToObjects(){
  if(!(document.getElementById('aiPrompt')?.value||'').trim()){toast('Choose or enter a motion first',{critical:true});return;}
  _startWorkflowTiming();
  if(authorMode==='auto'&&EXPERIMENT_CONTROLLED_MODE){startAutoWorkflow();return;}
  goStep('segment');
}
async function loadProcessedSketch(name,opts={}){
  if(taskMode&&name!==lockedSketch){toast('Sketch is locked for this task');return;}
  if(!opts.forceReload&&name===_activePreName&&cur?.name===name){
    renderSketchPicker();
    const confirm=document.getElementById('sketchConfirm');if(confirm) confirm.hidden=!!opts.autoConfirm;
    const confirmName=document.getElementById('confirmSketchName');if(confirmName) confirmName.textContent=name;
    return;
  }
  const request=++_loadSketchRequest;
  const previousName=_activePreName, previousConfirmed=sketchConfirmed;
  if(name!==previousName) _resetWorkflowTiming();
  _activePreName=name;
  sketchConfirmed=!!opts.autoConfirm;
  highestStepReached=sketchConfirmed?1:0;
  selectedMotionIndex=-1;
  document.getElementById('preGallery')?.classList.add('has-selection');
  document.querySelectorAll('.sp-card').forEach(el=>{
    const active=el.id===`pre-${name}`; el.classList.toggle('act',active); el.setAttribute('aria-pressed',String(active));
  });
  const confirm=document.getElementById('sketchConfirm'); if(confirm) confirm.hidden=true;
  document.getElementById('preGallery')?.setAttribute('aria-busy','true');
  const study = false;
  const folder = name;
  toast(`Loading "${name}"…`);
  try{
    const endpoint=`/api/processed_load?name=${encodeURIComponent(folder)}`;
    const resp=await fetch(endpoint);
    const data=await resp.json();
    if(!resp.ok) throw new Error(data.detail||'Load failed');
    if(request!==_loadSketchRequest) return;
    if(name!==previousName) resetControlledAutoState();
    showMainCanvas();
    // clear any prior simulated-render result
    document.getElementById('finalVideo')?.setAttribute('hidden','');
    document.getElementById('finalImg')?.setAttribute('hidden','');
    await _initSketchFromServer(data);
    renderSketchPicker();
    const confirmName=document.getElementById('confirmSketchName'); if(confirmName) confirmName.textContent=name;
    if(confirm) confirm.hidden=!!opts.autoConfirm;
    renderCaptionPanel(opts.caption||'');
    setStep(opts.autoConfirm?'sketch':'draw');
    const cw=document.querySelector('.canvas-wrap');if(cw){cw.style.display='';cw.classList.remove('sketch-in');void cw.offsetWidth;cw.classList.add('sketch-in');}
    logEvent('sketch_selected',{name});
    toast(`Loaded "${name}" · ${data.parsed_data?.strokes?.length||0} strokes`);
  }catch(err){
    if(request!==_loadSketchRequest) return;
    _activePreName=previousName; sketchConfirmed=previousConfirmed;
    renderSketchPicker(); updateStageAvailability();
    updateCaptionCta();
    toast(`Load failed: ${err.message}`,{critical:true});
  }finally{
    if(request===_loadSketchRequest) document.getElementById('preGallery')?.removeAttribute('aria-busy');
  }
}
async function _initSketchFromServer(data){const{sketch_name,parsed_data:pd,variants=[],active_prompt}=data;curVariants=variants;curPromptId=active_prompt||null;resetSegmentationState();const{canvasW:cW,canvasH:cH,totalFrames,strokes}=pd;const sid='sk_'+uid();await dbP('sketches',{id:sid,name:sketch_name,canvasW:cW,canvasH:cH,strokes,totalFrames,createdAt:Date.now()});await loadSketches();cur=sketches.find(s=>s.id===sid)||sketches[sketches.length-1];await _applyVariantData(pd);canvasZoom=1;fitCanvasToSketch(cW,cH);document.getElementById('fs').max=totalF-1;buildTicks();renderSkList();renderVariantBar();renderObjList();renderSGrid();renderPList();seekFrame(0);}

async function handleFileUpload(files){if(!files.length) return;const fm={};for(const f of files) fm[f.name]=f;let name=null;for(const k of Object.keys(fm)){if(k.endsWith('.svg')&&!k.endsWith('_color.svg')){name=k.replace(/\.svg$/,'');break;}}if(!name){toast('Need a .svg file');return;}if(!fm[name+'.svg']||!fm[name+'.png']){toast('Need both '+name+'.svg and '+name+'.png');return;}const fd=new FormData();fd.append('files',fm[name+'.svg'],name+'.svg');fd.append('files',fm[name+'.png'],name+'.png');[name+'_bbox.txt',name+'_semantic.txt',name+'_traj.txt',name+'_decomp.txt'].forEach(k=>{if(fm[k]) fd.append('files',fm[k],k);});toast('Uploading…');try{const resp=await fetch('/api/upload_folder',{method:'POST',body:fd});const data=await resp.json();if(!resp.ok) throw new Error(data.detail||'Upload failed');showMainCanvas();await _initSketchFromServer(data);_activePreName=data.sketch_name;sketchConfirmed=true;highestStepReached=1;renderCaptionPanel('');setStep('sketch');toast(`Loaded "${data.sketch_name}" · ${data.parsed_data.strokes.length} strokes`);loadPreprocessed();}catch(err){toast('Upload failed: '+err.message);}}

async function loadSketches(){sketches=await dbA('sketches');renderSkList();}
function renderSkList(){const el=document.getElementById('skList');el.innerHTML=sketches.map(sk=>`<div class="ski ${sk.id===cur?.id?'act':''}" onclick="switchSketchById('${sk.id}')"><div class="skdot"></div><div style="flex:1;min-width:0"><div class="skname">${sk.name}</div><div class="sksub">${sk.strokes?.length||0} strokes</div></div><button class="sk-del" onclick="event.stopPropagation();deleteSketch('${sk.id}')"><svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/></svg></button></div>`).join('')||'<div class="empty" style="padding:8px 13px">None loaded</div>';}
async function switchSketchById(id){const sk=sketches.find(s=>s.id===id);if(!sk) return;const endpoint=`/api/processed_load?name=${encodeURIComponent(sk.name)}`;try{const resp=await fetch(endpoint);const data=await resp.json();if(resp.ok){showMainCanvas();await _initSketchFromServer(data);return;}}catch{}cur=sk;frame=0;selObj=null;selStroke=null;totalF=sk.totalFrames||20;resetSegmentationState();const all=await dbA('assignments','sketchId',id);assigns=all.filter(a=>a.strokeId!==undefined);objects=all.filter(a=>a._type==='ometa').map(m=>({id:m.objectId,name:m.name,color:m.color,isBackground:m.isBackground,sketchId:id}));allTrajs=await dbA('trajectories','sketchId',id);prompts=await dbA('prompts','sketchId',id);trajs=allTrajs;showMainCanvas();canvasZoom=1;fitCanvasToSketch(sk.canvasW,sk.canvasH);document.getElementById('fs').max=totalF-1;buildTicks();renderSkList();renderVariantBar();renderObjList();renderSGrid();renderPList();seekFrame(0);}
async function deleteSketch(id){for(const s of await dbA('assignments','sketchId',id)) await dbD('assignments',s.id);for(const t of await dbA('trajectories','sketchId',id)) await dbD('trajectories',t.id);for(const p of await dbA('prompts','sketchId',id)) await dbD('prompts',p.id);await dbD('sketches',id);if(cur?.id===id){cur=null;objects=[];assigns=[];trajs=[];prompts=[];curVariants=[];curPromptId=null;selObj=null;selStroke=null;resetSegmentationState();document.getElementById('mc')._sc=null;redraw();renderObjList();renderPList();renderTF();renderSGrid();renderVariantBar();}await loadSketches();toast('Sketch deleted');}

async function runSegmentation() {
  if (!cur) { toast('Load a sketch first'); return; }
  
  const segStatusEl = document.getElementById('segStatus');
  const runBtn = document.getElementById('segRunBtn');
  const textPrompt = (document.getElementById('segPrompt')?.value || '').trim();
  
  if (!textPrompt) { toast('Enter object names first'); return; }
  
  const folderId = cur.name;
  const imageName = `${cur.name}.png`;
  runBtn.disabled = true;
  
  // Xóa interval cũ nếu có
  if (segProgIv) { clearInterval(segProgIv); segProgIv = null; }
  
  let currentProg = 0;
  
  // TẠO TIẾN TRÌNH GIẢ LẬP TĂNG DẦN ĐỀU
  segProgIv = setInterval(() => {
    // Tăng chậm dần khi đạt mức cao để không bao giờ vượt quá 85% lúc chưa xong
    if (currentProg < 50) currentProg += 2;
    else if (currentProg < 75) currentProg += 1;
    else if (currentProg < 85) currentProg += 0.5;
    
    setSegProgress(currentProg);
    if (segStatusEl) segStatusEl.textContent = `Running Grounded-SAM (${Math.floor(currentProg)}%)...`;
  }, 400); // Cứ 0.4s cập nhật 1 lần
  
  try {
    // 1. GỌI API RUN
    const runResp = await fetch('/api/segment/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ folder_id: folderId, image_name: imageName, text_prompt: textPrompt })
    });
    
    const runData = await runResp.json();
    if (!runResp.ok) throw new Error(runData.detail || 'Segmentation failed');
    
    // SAM chạy xong, ép tiến độ lên 90%
    currentProg = 90;
    setSegProgress(currentProg);
    setSegPreview(runData.preview_url || null);
    if (segStatusEl) segStatusEl.textContent = 'Applying segmentation & writing files (90%)...';
    
    const objCount = Object.keys(runData.semantic || {}).length;
    
    // 2. GỌI API ACCEPT
    const acceptResp = await fetch('/api/segment/accept', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sketch_name: cur.name,
        folder_id: folderId,
        image_name: imageName,
        prompt_id: curPromptId || '',
        prompt_label: textPrompt
      })
    });
    
    const acceptData = await acceptResp.json();
    if (!acceptResp.ok) throw new Error(acceptData.detail || 'Accept failed');
    
    curPromptId = acceptData.prompt_id || curPromptId;
    if (Array.isArray(acceptData.variants)) curVariants = acceptData.variants;
    
    await _mergeAISegmentation({
      objects: Object.keys(acceptData.semantic || {}).map(name => ({ name })),
      assignments: acceptData.semantic || {},
      prompts: []
    });
    
    // 3. HOÀN THÀNH - LÊN 100%
    clearInterval(segProgIv);
    setSegProgress(100);
    setSegPreview(null);
    renderVariantBar();
    setStep('segment');
    
    if (segStatusEl) segStatusEl.textContent = 'Segmentation applied successfully (100%).';
    toast(`Segmentation applied: ${objCount} object(s)`);
    
    setTimeout(() => {
      setSegProgress(-1);
      if (segStatusEl) segStatusEl.textContent = '';
    }, 2000);
    
  } catch (err) {
    clearInterval(segProgIv);
    setSegProgress(-1);
    if (segStatusEl) segStatusEl.textContent = `Segmentation failed: ${err.message}`;
    toast(`Segmentation failed: ${err.message}`);
  } finally {
    runBtn.disabled = false;
  }
}
const STEPS=['draw','sketch','segment','traj','anim'];
let _prevStep=null;
const STAGE_COPY={
  draw:{kicker:'Stage 1 · Sketch',title:'Choose your starting sketch',description:'Select a sketch to preview it here. You’ll confirm before moving on.'},
  sketch:{kicker:'Stage 2 · Caption',title:'Give the sketch a sense of motion',description:'Choose a suggestion or describe the movement in your own words.'},
  segment:{kicker:'Stage 3 · Objects',title:'Shape the moving parts',description:'Review the objects and group strokes directly on the canvas.'},
  traj:{kicker:'Stage 4 · Trajectory',title:'Direct the movement',description:'Choose an object and refine how it travels through the scene.'},
  anim:{kicker:'Stage 5 · Render',title:'Bring your sketch to life',description:'Review the scene, then use Render to create the final animation.'}
};
const RENDER_COMPLETE_COPY={kicker:'ANIMATION COMPLETE',title:'Your animation is ready!',description:'Take a moment to review the final result.'};
function _stepAvailable(s){
  const idx=STEPS.indexOf(s), caption=(document.getElementById('aiPrompt')?.value||'').trim();
  if(authorMode==='auto'&&EXPERIMENT_CONTROLLED_MODE&&idx>=2){
    if(!autoWorkflowStarted) return false;
    if(s==='traj'&&!autoAcceptedObjects) return false;
    if(s==='anim'&&!autoAcceptedTrajectory) return false;
  }
  if(idx<=highestStepReached) return true;
  if(s==='draw') return true;
  if(s==='sketch') return !!cur&&sketchConfirmed;
  if(s==='segment') return !!cur&&sketchConfirmed&&!!caption;
  if(s==='traj') return !!cur&&objects.some(o=>!o.isBackground);
  if(s==='anim') return !!cur&&trajs.some(t=>t.frames?.length);
  return false;
}
function updateStageAvailability(){
  STEPS.forEach(id=>{
    const el=document.getElementById('step-'+id); if(!el) return;
    const available=_stepAvailable(id);
    el.disabled=!available;
    el.classList.toggle('locked',!available);
    el.classList.toggle('available',available);
    el.setAttribute('aria-disabled',String(!available));
    if(!available) el.title='Complete the previous stage to unlock'; else el.removeAttribute('title');
  });
  updateStageArrows();
}
function updateStageArrows(){
  const current=_prevStep||document.body.dataset.stage||STEPS[0];
  const currentIndex=Math.max(0,STEPS.indexOf(current));
  const previous=document.getElementById('stagePrevious');
  const next=document.getElementById('stageNext');
  if(previous){
    const disabled=currentIndex===0;
    previous.disabled=disabled;
    previous.setAttribute('aria-disabled',String(disabled));
  }
  if(next){
    const nextStep=STEPS[currentIndex+1];
    const disabled=!nextStep||!_stepAvailable(nextStep);
    next.disabled=disabled;
    next.setAttribute('aria-disabled',String(disabled));
  }
}
function navigateStage(direction){
  const current=_prevStep||document.body.dataset.stage||STEPS[0];
  const targetIndex=STEPS.indexOf(current)+(direction<0?-1:1);
  if(targetIndex<0||targetIndex>=STEPS.length) return;
  goStep(STEPS[targetIndex]);
}
function continueFromRightPanel(){
  const current=document.body.dataset.stage;
  if(current!=='segment'&&current!=='traj') return;
  navigateStage(1);
}
function _setLeftContext(step,direction){
  const nextId=step==='draw'?'sketchPickerView':step==='sketch'?'captionView':'workflowSummaryView';
  if(nextId==='workflowSummaryView') _updateWorkflowSummary(step);
  const next=document.getElementById(nextId);
  if(!next) return;
  const current=[...document.querySelectorAll('.left-view')].find(v=>!v.hidden&&v!==next);
  if(!current){ next.hidden=false; next.classList.add('active'); return; }
  if(current===next) return;
  clearTimeout(_leftTransitionTimer);
  const forward=direction>=0;
  current.classList.remove('active','context-enter-right','context-enter-left');
  current.classList.add(forward?'context-leave-left':'context-leave-right');
  next.hidden=false;
  next.classList.remove('context-leave-left','context-leave-right','context-enter-right','context-enter-left');
  next.classList.add('active',forward?'context-enter-right':'context-enter-left');
  _leftTransitionTimer=setTimeout(()=>{
    current.hidden=true;
    current.classList.remove('context-leave-left','context-leave-right');
    next.classList.remove('context-enter-right','context-enter-left');
  },360);
}
function _refitCanvasSoon(){
  if(!cur) return;
  [30,430].forEach(delay=>setTimeout(()=>{fitCanvasToSketch(cur.canvasW,cur.canvasH);redraw();},delay));
}
function _updateRenderActionButton(){
  const renderAction=document.getElementById('renderAction');
  if(!renderAction) return;
  const onAnim=document.body.dataset.stage==='anim';
  const show=onAnim&&renderPhase!=='complete';
  renderAction.hidden=!show;
  renderAction.classList.toggle('is-visible',show);
  renderAction.disabled=onAnim&&renderPhase==='rendering';
}
function _syncStageLayout(step,direction){
  document.body.dataset.stage=step;
  _updateRenderActionButton();
  _updateManualReturnControls();
  const right=document.getElementById('rightPanel');
  const rightVisible=step==='segment'||step==='traj';
  if(right){right.classList.toggle('is-visible',rightVisible);right.classList.toggle('trajectory-only',step==='traj');right.setAttribute('aria-hidden',String(!rightVisible));}
  if(step==='segment') switchRP('objects');
  else if(step==='traj') switchRP('trajectory');
  else setTool('select');
  _setLeftContext(step,direction);
  const copy=(step==='anim'&&renderPhase==='complete')?RENDER_COMPLETE_COPY:(STAGE_COPY[step]||STAGE_COPY.draw);
  const kicker=document.getElementById('workspaceKicker'),title=document.getElementById('workspaceTitle'),description=document.getElementById('workspaceDescription');
  if(kicker) kicker.textContent=copy.kicker;if(title) title.textContent=copy.title;if(description) description.textContent=copy.description;
  const workspace=document.querySelector('.ccol');
  if(workspace){workspace.classList.remove('scene-forward','scene-back');void workspace.offsetWidth;workspace.classList.add(direction>=0?'scene-forward':'scene-back');}
  const renderWaitOverlay=document.getElementById('renderWaitOverlay');
  if(renderWaitOverlay) renderWaitOverlay.hidden=!(step==='anim'&&(renderPhase==='rendering'||renderPhase==='error'));
  if(step==='anim'&&renderPhase==='complete') showControlledFinal();
  _renderAutoAgentPanel();
  _refitCanvasSoon();
}
function setStep(s){
  if(!STEPS.includes(s)) return;
  _trackWorkflowStageTransition(s);
  const oldIndex=Math.max(0,STEPS.indexOf(_prevStep));
  const newIndex=STEPS.indexOf(s),direction=newIndex>=oldIndex?1:-1;
  const changed = s!==_prevStep; _prevStep=s;
  if(changed) _handleControlledAutoStageExit(s);
  highestStepReached=Math.max(highestStepReached,newIndex);
  STEPS.forEach(id=>{
    const el=document.getElementById('step-'+id);
    if(!el) return;
    el.classList.remove('act','done','visited');
    const idx=STEPS.indexOf(id),ci=STEPS.indexOf(s);
    if(idx<ci) el.classList.add('done');
    else if(idx===ci) el.classList.add('act');
    if(idx<=highestStepReached) el.classList.add('visited');
    if(idx===ci) el.setAttribute('aria-current','step'); else el.removeAttribute('aria-current');
  });
  updateStageAvailability();
  updateRailIndicator();
  _syncStageLayout(s,direction);
  const ft=document.getElementById('rpFooter'); if(ft) ft.hidden = (s!=='anim'||renderStageState!=='preview');
  clearStrokeSelection();
  logEvent('stage', { step: s });
  if(changed) setTimeout(()=>maybeAutoGenerate(s),80);
}
function _hideFinalMedia(){
  const video=document.getElementById('finalVideo');
  if(video){video.hidden=true;try{video.pause();}catch{}}
  const image=document.getElementById('finalImg');if(image) image.hidden=true;
}
function goStep(s){
  if(!_stepAvailable(s)){toast('Complete the previous stage to continue',{critical:true});return;}
  if(s==='anim'&&renderPhase!=='preview'){
    showMainCanvas(); setStep(s);
    return;
  }
  _hideFinalMedia();
  if(s==='draw'){
    if(cur) showMainCanvas();
    else if(pendingNewSketchName) showDrawCanvas();
    else showEmptyCanvas();
    setStep('draw'); setTool('select');
    return;
  }
  if(s==='anim') renderStageState='preview';
  showMainCanvas(); setStep(s);
  if(s==='anim') _showRenderPreview();
}

/* §23 — in Auto mode, generation starts automatically on entering Objects / Trajectory. */
let _autoGenBusy=false;
async function maybeAutoGenerate(step){
  if(authorMode!=='auto' || !cur || _autoGenBusy) return;
  if(EXPERIMENT_CONTROLLED_MODE){
    if(_controlledAutoActive()) await _resumeControlledAutoPresentation(step);
    return;
  }
  const study = !!(window.OSStudy?.enabled && OSStudy.fixtures);
  const caption=(document.getElementById('aiPrompt')?.value||'').trim();
  if(step==='segment'){
    const hasObjs = objects.some(o=>!o.isBackground);
    if(hasObjs || (!study && !caption)) return;
    _autoGenBusy=true;
    try{ await showGenOverlay('Detecting objects…'); await (study ? runStudyPipeline('segment') : runAIPipeline()); }
    finally{ _autoGenBusy=false; hideGenOverlay(); }
  } else if(step==='traj'){
    const hasTraj = trajs.some(t=>t.frames?.length);
    if(hasTraj || !objects.some(o=>!o.isBackground)) return;
    _autoGenBusy=true;
    try{ await showGenOverlay('Planning motion…'); await (study ? runStudyPipeline('traj') : genTraj()); }
    finally{ _autoGenBusy=false; hideGenOverlay(); }
  }
}

/* ════════ Deterministic participant-visible AUTO workflow ════════ */
function _fixtureMeta(name=fixtureName||_activePreName){return controlledFixtureCatalog.get(name)||null;}
/* Stage 5 Render must resolve the active fixture regardless of AUTO/MANUAL mode —
   fixtureName is only ever set by the AUTO workflow, so MANUAL falls back to the
   picked sketch name (every sketch in this study is one of the controlled fixtures). */
function _renderFixtureName(){ return fixtureName||_activePreName||null; }

function _autoStageForStep(step){
  return step==='segment'?'objects':step==='traj'?'trajectory':null;
}

function _autoReducedMotion(){
  return window.matchMedia?.('(prefers-reduced-motion: reduce)').matches||false;
}

function _stopAutoTimeouts(){
  for(const task of autoPresentationTimeouts){
    clearTimeout(task.id);
    task.resolve(false);
  }
  autoPresentationTimeouts.clear();
  for(const animation of autoPresentationAnimations){
    cancelAnimationFrame(animation.id);
    animation.resolve(false);
  }
  autoPresentationAnimations.clear();
}

function _cancelAutoPresentation({preservePhase=false}={}){
  autoPresentationGeneration+=1;
  autoPresentationRunning=false;
  _stopAutoTimeouts();
  stopFramePlayback();
  if(!preservePhase){
    autoAgentPhase='idle';
    autoTypedRationale='';
  }
}

function _beginAutoPresentation(stage){
  _cancelAutoPresentation();
  autoPresentationRunning=true;
  autoReviewStage=stage;
  autoAgentPhase='processing';
  autoRationale='';
  autoTypedRationale='';
  const request=document.getElementById('autoReviewRequest');if(request) request.value='';
  const note=document.getElementById('autoReviewNote');if(note) note.textContent='';
  _renderAutoAgentPanel();
  return autoPresentationGeneration;
}

function _autoWait(ms,token){
  return new Promise(resolve=>{
    if(token!==autoPresentationGeneration){resolve(false);return;}
    const task={id:null,resolve};
    task.id=setTimeout(()=>{
      autoPresentationTimeouts.delete(task);
      resolve(token===autoPresentationGeneration);
    },ms);
    autoPresentationTimeouts.add(task);
  });
}

function _autoAnimate(duration,token,onFrame){
  return new Promise(resolve=>{
    if(token!==autoPresentationGeneration){resolve(false);return;}
    const started=performance.now();
    const animation={id:null,resolve};
    const finish=value=>{autoPresentationAnimations.delete(animation);resolve(value);};
    const tick=now=>{
      if(token!==autoPresentationGeneration){finish(false);return;}
      const progress=Math.min(1,(now-started)/Math.max(1,duration));
      onFrame(progress);
      if(progress>=1){finish(true);return;}
      animation.id=requestAnimationFrame(tick);
    };
    autoPresentationAnimations.add(animation);
    animation.id=requestAnimationFrame(tick);
  });
}

function _setTrajectoryEditingReadOnly(readOnly){
  ['wpx','wpy'].forEach(id=>{const input=document.getElementById(id);if(input) input.disabled=readOnly;});
  document.querySelectorAll('.traj-edit-bottom>.wp-row button').forEach(button=>button.disabled=readOnly);
  document.querySelector('.traj-edit-bottom')?.classList.toggle('is-read-only',readOnly);
}

function _renderAutoAgentPanel(){
  const stage=_autoStageForStep(document.body.dataset.stage);
  const active=_controlledAutoActive()&&stage===autoReviewStage&&autoAgentPhase!=='idle';
  const panel=document.getElementById('autoAgentPanel');
  const controls=document.getElementById('autoReviewControls');
  const skeleton=document.getElementById('autoObjectSkeleton');
  const objectResult=document.getElementById('objectResultContent');
  const trajectoryResult=document.getElementById('trajectoryResultContent');
  const tabbar=document.querySelector('#rightPanel .tabbar');

  if(panel) panel.hidden=!active;
  if(!active){
    if(controls) controls.hidden=true;
    if(skeleton) skeleton.hidden=true;
    if(objectResult) objectResult.hidden=false;
    if(trajectoryResult) trajectoryResult.hidden=false;
    if(tabbar) tabbar.querySelectorAll('button').forEach(button=>button.disabled=false);
    _setTrajectoryEditingReadOnly(false);
    return;
  }

  panel.dataset.phase=autoAgentPhase;
  panel.setAttribute('aria-busy',String(autoAgentPhase==='processing'||autoAgentPhase==='typing'||autoAgentPhase==='revealing'));
  const processing=autoAgentPhase==='processing';
  const status=document.getElementById('autoAgentStatus');
  const detail=document.getElementById('autoAgentDetail');
  const dots=document.getElementById('autoAgentDots');
  const analysis=document.getElementById('autoAgentAnalysis');
  const rationale=document.getElementById('autoReviewRationale');
  const cursor=document.getElementById('autoTypewriterCursor');
  if(status) status.textContent=processing?(stage==='objects'?'Analyzing object groups…':'Analyzing motion paths…'):'Analysis ready';
  if(detail){
    detail.textContent=stage==='objects'?'Identifying moving regions and stroke relationships.':'Evaluating object movement across frames.';
    detail.hidden=!processing;
  }
  if(dots) dots.hidden=!processing;
  if(analysis) analysis.hidden=processing;
  if(rationale) rationale.textContent=autoTypedRationale;
  if(cursor) cursor.hidden=autoAgentPhase!=='typing';

  const waiting=autoAgentPhase==='processing'||autoAgentPhase==='typing';
  if(skeleton) skeleton.hidden=stage!=='objects'||!waiting;
  if(objectResult) objectResult.hidden=stage==='objects'&&waiting;
  if(trajectoryResult) trajectoryResult.hidden=stage==='trajectory'&&!autoTrajectoryVisible;
  if(tabbar){
    const lockObjectTabs=stage==='objects'&&autoAgentPhase!=='ready';
    tabbar.querySelectorAll('button').forEach(button=>button.disabled=lockObjectTabs);
  }
  _setTrajectoryEditingReadOnly(stage==='trajectory');

  const showActions=autoAgentPhase==='ready'&&!(stage==='objects'&&autoAcceptedObjects)&&!(stage==='trajectory'&&autoAcceptedTrajectory);
  if(controls) controls.hidden=!showActions;
  const feedback=document.getElementById('autoReviewFeedback');
  const rerun=document.getElementById('autoReviewRerun');
  if(feedback) feedback.hidden=!showActions||stage==='trajectory';
  if(rerun){
    rerun.hidden=!showActions;
    rerun.disabled=false;
  }
}

function _setAutoAgentPhase(phase){
  autoAgentPhase=phase;
  _renderAutoAgentPanel();
}

async function _typeAutoRationale(text,token){
  autoRationale=String(text||'');
  autoTypedRationale='';
  _setAutoAgentPhase('typing');
  if(_autoReducedMotion()){
    autoTypedRationale=autoRationale;
    _renderAutoAgentPanel();
    return _autoWait(120,token);
  }
  for(const character of autoRationale){
    if(token!==autoPresentationGeneration) return false;
    autoTypedRationale+=character;
    _renderAutoAgentPanel();
    const pause=character==='.'?120:character===','?80:AUTO_TYPEWRITER_CHAR_MS;
    if(!await _autoWait(pause,token)) return false;
  }
  if(!await _autoWait(400,token)) return false;
  const cursor=document.getElementById('autoTypewriterCursor');if(cursor) cursor.hidden=true;
  return true;
}

function _animateObjectColor(objectId,token){
  autoObjectRevealAlpha.set(objectId,.25);
  return _autoAnimate(AUTO_OBJECT_COLOR_REVEAL_MS,token,progress=>{
    autoObjectRevealAlpha.set(objectId,.25+.75*progress);
    redraw();
  });
}

async function _revealControlledObjects(token){
  autoVisibleObjectIds=new Set();
  autoObjectRevealAlpha=new Map();
  autoNewlyRevealedObjectId=null;
  _setAutoAgentPhase('revealing');
  renderObjList();
  redraw();
  const foreground=objects.filter(object=>!object.isBackground);
  for(const object of foreground){
    if(token!==autoPresentationGeneration) return false;
    autoVisibleObjectIds.add(object.id);
    autoNewlyRevealedObjectId=object.id;
    renderObjList();
    void _animateObjectColor(object.id,token);
    if(!await _autoWait(_autoReducedMotion()?20:AUTO_OBJECT_ROW_STAGGER_MS,token)) return false;
  }
  if(!await _autoWait(_autoReducedMotion()?20:AUTO_OBJECT_COLOR_REVEAL_MS,token)) return false;
  autoNewlyRevealedObjectId=null;
  foreground.forEach(object=>autoObjectRevealAlpha.set(object.id,1));
  renderObjList();
  redraw();
  return true;
}

function _showCompletedAutoStage(stage){
  autoReviewStage=stage;
  autoAgentPhase='ready';
  if(stage==='objects'){
    autoRationale=autoSemanticFixtureData?.reasoning||autoRationale||'';
    autoTypedRationale=autoRationale;
    autoVisibleObjectIds=new Set(objects.filter(object=>!object.isBackground).map(object=>object.id));
    autoVisibleObjectIds.forEach(id=>autoObjectRevealAlpha.set(id,1));
    renderObjList();
  }else{
    autoRationale=autoTrajectoryFixtureData.get(trajectoryRevision)?.reasoning||autoRationale||'';
    autoTypedRationale=autoRationale;
    autoTrajectoryVisible=true;
    autoTrajectoryPathAlpha=1;
    renderTF();
  }
  _renderAutoAgentPanel();
  redraw();
}

function _handleControlledAutoStageExit(nextStep){
  if(!_controlledAutoActive()) return;
  const nextStage=_autoStageForStep(nextStep);
  if(nextStage!=='trajectory') closeAutoRevisionChat({restoreFocus:false});
  if(autoReviewStage&&nextStage!==autoReviewStage){
    if(autoProcessingStage===autoReviewStage) _setAutoProcessing(autoReviewStage,false);
    _cancelAutoPresentation({preservePhase:autoAgentPhase==='ready'});
    if(autoAgentPhase!=='ready') autoReviewStage=null;
    _renderAutoAgentPanel();
  }else if(nextStep!=='traj'){
    stopFramePlayback();
  }
}

async function _resumeControlledAutoPresentation(step){
  const stage=_autoStageForStep(step);
  if(!stage||autoPresentationRunning) return;
  if(stage==='objects'){
    if(autoObjectPresentationComplete){_showCompletedAutoStage('objects');return;}
    await _runControlledObjectsPresentation();
  }else if(stage==='trajectory'&&autoAcceptedObjects){
    if(autoTrajectoryPresentationComplete.has(trajectoryRevision)){
      _showCompletedAutoStage('trajectory');
      return;
    }
    await _runControlledTrajectoryPresentation(trajectoryRevision);
  }
}

async function _fetchFixtureJson(url){
  const response=await fetch(url);
  const data=await response.json().catch(()=>({}));
  if(!response.ok) throw new Error(data.detail||'The controlled AUTO result is unavailable.');
  return data;
}

function _setAutoProcessing(stage, active){
  autoProcessingStage=active?stage:null;
  document.body.classList.toggle('auto-workflow-processing',!!active);
  document.querySelectorAll('.step.auto-processing').forEach(el=>el.classList.remove('auto-processing'));
  if(active){
    const id=stage==='objects'?'segment':stage==='trajectory'?'traj':'anim';
    document.getElementById(`step-${id}`)?.classList.add('auto-processing');
  }
  const btn=document.getElementById('continueObjectsBtn');
  if(btn&&stage==='objects'&&active){btn.innerHTML='PREPARING OBJECTS…';btn.disabled=true;}
  else updateCaptionCta();
}

function _setAutoInlineMessage(text){
  const message=document.getElementById('autoFixtureMessage');
  if(message){message.textContent=text||'';message.hidden=!text;}
}

async function startAutoWorkflow(){
  if(autoProcessingStage||authorMode!=='auto'||!cur) return;
  const name=_activePreName||cur.name;
  const caption=(document.getElementById('aiPrompt')?.value||'').trim();
  if(!caption){toast('Choose or enter a motion first',{critical:true});return;}
  fixtureName=name;
  autoWorkflowStarted=true;
  autoAcceptedObjects=false;
  autoAcceptedTrajectory=false;
  objectRevision=1;
  trajectoryRevision=1;
  revisionRequests=[];
  autoObjectPresentationComplete=false;
  autoTrajectoryPresentationComplete=new Set();
  autoSemanticFixtureData=null;
  autoTrajectoryFixtureData=new Map();
  autoAppliedTrajectoryRevision=null;
  autoVisibleObjectIds=new Set();
  autoObjectRevealAlpha=new Map();
  autoTrajectoryVisible=false;
  autoTrajectoryPathAlpha=0;
  document.body.classList.add('controlled-auto-active');
  applyMode();
  logEvent('auto_workflow_start',{
    mode:authorMode,sketch:name,caption:(document.getElementById('aiPrompt')?.value||'').trim(),timestamp:Date.now()
  });
  goStep('segment');
  await _runControlledObjectsPresentation();
}

async function _runControlledObjectsPresentation(feedback=''){
  if(autoPresentationRunning||!_controlledAutoActive()) return;
  const token=_beginAutoPresentation('objects');
  _setAutoProcessing('objects',true);
  try{
    const response=await fetch('/api/auto/objects',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({
        sketch_name:fixtureName,
        prompt:(document.getElementById('aiPrompt')?.value||'').trim(),
        revision:objectRevision,
        feedback,
        use_fixture:UI_TEST_MODE
      })
    });
    const data=await response.json().catch(()=>({}));
    if(!response.ok) throw new Error(data.detail||'Gemini object segmentation failed.');
    autoSemanticFixtureData=data;
    if(token!==autoPresentationGeneration) return;
    await _applyControlledSemantic(data);
    if(token!==autoPresentationGeneration) return;
    _setAutoProcessing('objects',false);
    if(!await _typeAutoRationale(data.reasoning||'Gemini localized the requested objects and assigned the matching sketch strokes.',token)) return;
    if(!await _revealControlledObjects(token)) return;
    autoObjectPresentationComplete=true;
    _setAutoAgentPhase('ready');
    logEvent('auto_result_revealed',{stage:'objects',sketch:fixtureName,revision:objectRevision,timestamp:Date.now()});
  }catch(error){
    if(token!==autoPresentationGeneration) return;
    _setAutoProcessing('objects',false);
    autoAgentPhase='idle';
    autoReviewStage=null;
    _renderAutoAgentPanel();
    _setAutoInlineMessage(error.message||'The controlled AUTO result is unavailable.');
    toast(error.message||'The controlled AUTO result is unavailable.',{critical:true});
    logEvent('auto_fixture_error',{stage:'objects',sketch:fixtureName,message:String(error.message||error),timestamp:Date.now()});
  }finally{
    if(token===autoPresentationGeneration) autoPresentationRunning=false;
  }
}

async function _applyControlledSemantic(data){
  const foreground=(data.objects||[]).filter(item=>String(item.name).trim().toLowerCase()!=='background');
  const validStrokeIds=new Set((cur?.strokes||[]).map(stroke=>stroke.id));
  const assignments={};
  for(const item of foreground){
    assignments[item.name]=(item.strokeIds||[]).filter(strokeId=>validStrokeIds.has(strokeId));
  }
  await _applyVariantData({
    objects:foreground.map(item=>({name:item.name})),
    assignments,
    trajectories:{},
    prompts:data.prompts||[],
    totalFrames:20
  });
  selObj=objects[0]?.id||null;
  frame=0;
  selObj=null;
  renderObjList();renderSGrid();renderTF();seekFrame(0);redraw();
}

async function _applyControlledTrajectory(data){
  const previous=await dbA('trajectories','sketchId',cur.id);
  for(const trajectory of previous) await dbD('trajectories',trajectory.id);
  allTrajs=[];trajs=[];
  const objectByName=new Map(objects.map(object=>[object.name.toLowerCase(),object]));
  const variant=curVarId||'default';
  for(const [name,rawFrames] of Object.entries(data.trajectories||{})){
    const object=objectByName.get(String(name).toLowerCase());
    if(!object) continue;
    const frames=(rawFrames||[]).map((raw,index)=>{
      const width=(raw.w??0)*TRAJ_SCALE,height=(raw.h??0)*TRAJ_SCALE;
      const cx=(raw.cx??((raw.x??0)+(raw.w??0)/2))*TRAJ_SCALE;
      const cy=(raw.cy??((raw.y??0)+(raw.h??0)/2))*TRAJ_SCALE;
      return {frame:raw.frame??index,cx,cy,w:width,h:height,x:cx-width/2,y:cy-height/2,isKeyframe:index===0};
    });
    const trajectory={id:uid(),sketchId:cur.id,varId:variant,objectId:object.id,objectName:object.name,frames};
    await dbP('trajectories',trajectory);
    allTrajs.push(trajectory);
  }
  if(!allTrajs.length) throw new Error('The controlled trajectory does not match the loaded objects.');
  trajs=allTrajs;
  totalF=Math.max(1,data.total_frames||Math.max(...trajs.map(item=>item.frames.length)));
  const timeline=document.getElementById('fs');if(timeline) timeline.max=totalF-1;
  trajectoryRevision=data.revision;
  selObj=trajs[0].objectId;
  frame=0;
  autoAppliedTrajectoryRevision=data.revision;
  buildTicks();renderTF();seekFrame(0);redraw();
}

function closeAutoReview(){
  _cancelAutoPresentation();
  autoReviewStage=null;
  autoAgentPhase='idle';
  _renderAutoAgentPanel();
}

async function _prepareControlledTrajectory(revision){
  trajectoryRevision=revision;
  autoTrajectoryVisible=false;
  autoTrajectoryPathAlpha=0;
  if(document.body.dataset.stage!=='traj') goStep('traj');
  await _runControlledTrajectoryPresentation(revision);
}

async function _runControlledTrajectoryPresentation(revision){
  if(autoPresentationRunning||!_controlledAutoActive()) return;
  const token=_beginAutoPresentation('trajectory');
  autoTrajectoryVisible=false;
  autoTrajectoryPathAlpha=0;
  seekFrame(0);
  _setAutoProcessing('trajectory',true);
  try{
    const revisionRequest=revisionRequests.find(item=>item.toRevision===revision)?.request||'';
    const response=await fetch('/api/auto/trajectory',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({
        sketch_name:fixtureName,
        prompt:(document.getElementById('aiPrompt')?.value||'').trim(),
        revision,
        feedback:revisionRequest,
        use_fixture:UI_TEST_MODE
      })
    });
    const data=await response.json().catch(()=>({}));
    if(!response.ok) throw new Error(data.detail||'Gemini trajectory generation failed.');
    autoTrajectoryFixtureData.set(revision,data);
    if(token!==autoPresentationGeneration) return;
    if(autoAppliedTrajectoryRevision!==revision) await _applyControlledTrajectory(data);
    if(token!==autoPresentationGeneration) return;
    _setAutoProcessing('trajectory',false);
    if(!await _typeAutoRationale(data.reasoning||'Gemini planned a 20-frame motion path for each object.',token)) return;
    autoTrajectoryVisible=true;
    autoTrajectoryPathAlpha=0;
    _setAutoAgentPhase('revealing');
    const result=document.getElementById('trajectoryResultContent');
    if(result){result.classList.remove('is-revealed');void result.offsetWidth;result.classList.add('is-revealed');}
    seekFrame(0);
    if(!await _autoAnimate(_autoReducedMotion()?20:AUTO_TRAJECTORY_REVEAL_MS,token,progress=>{
      autoTrajectoryPathAlpha=progress;
      redraw();
    })) return;
    autoTrajectoryPathAlpha=1;
    autoTrajectoryPresentationComplete.add(revision);
    _setAutoAgentPhase('ready');
    logEvent('auto_result_revealed',{stage:'trajectory',sketch:fixtureName,fixture_revision:revision,timestamp:Date.now()});
    startTrajectoryPlayback();
  }catch(error){
    if(token!==autoPresentationGeneration) return;
    _setAutoProcessing('trajectory',false);
    autoAgentPhase='idle';
    autoReviewStage=null;
    _renderAutoAgentPanel();
    _setAutoInlineMessage(error.message||'The controlled trajectory is unavailable.');
    toast(error.message||'The controlled trajectory is unavailable.',{critical:true});
    logEvent('auto_fixture_error',{stage:'trajectory',sketch:fixtureName,revision,message:String(error.message||error),timestamp:Date.now()});
  }finally{
    if(token===autoPresentationGeneration) autoPresentationRunning=false;
  }
}

async function autoReviewAccept(){
  const stage=autoReviewStage;if(!stage||autoAgentPhase!=='ready') return;
  stopFramePlayback();
  logEvent('auto_review_action',{action:'accept',mode:authorMode,sketch:fixtureName,caption:(document.getElementById('aiPrompt')?.value||'').trim(),stage,fixture_revision:stage==='trajectory'?trajectoryRevision:null,timestamp:Date.now()});
  closeAutoReview();
  if(stage==='objects'){
    autoAcceptedObjects=true;
    updateStageAvailability();
    await _prepareControlledTrajectory(1);
    return;
  }
  autoAcceptedTrajectory=true;
  updateStageAvailability();
  _setAutoProcessing('render',true);
  await new Promise(resolve=>setTimeout(resolve,260));
  goStep('anim');
  _setAutoProcessing('render',false);
}

function autoReviewEdit(){
  const stage=autoReviewStage;if(!stage||autoAgentPhase!=='ready') return;
  stopFramePlayback();
  logEvent('auto_review_action',{action:'edit_manually',mode:authorMode,sketch:fixtureName,caption:(document.getElementById('aiPrompt')?.value||'').trim(),stage,fixture_revision:stage==='trajectory'?trajectoryRevision:null,timestamp:Date.now()});
  closeAutoReview();
  autoWorkflowStarted=false;
  autoProcessingStage=null;
  manualOverrideLocked=true;
  document.body.classList.remove('controlled-auto-active');
  setMode('manual',{force:true});
  if(stage==='objects') switchRP('objects');
  else switchRP('trajectory');
}

/* Sanctioned way back into AUTO after an EDIT MANUALLY detour — resumes the controlled
   workflow at the next stage without disturbing the manual edits just made. */
async function returnToAutoContinue(){
  if(authorMode!=='manual'||!manualOverrideLocked||!fixtureName) return;
  const step=document.body.dataset.stage;
  if(step!=='segment'&&step!=='traj') return;
  manualOverrideLocked=false;
  autoWorkflowStarted=true;
  document.body.classList.add('controlled-auto-active');
  setMode('auto',{force:true});
  logEvent('auto_review_action',{action:'return_to_auto',mode:'auto',sketch:fixtureName,stage:step==='segment'?'objects':'trajectory',timestamp:Date.now()});
  if(step==='segment'){
    autoAcceptedObjects=true;
    updateStageAvailability();
    await _prepareControlledTrajectory(1);
    return;
  }
  autoAcceptedTrajectory=true;
  updateStageAvailability();
  _setAutoProcessing('render',true);
  await new Promise(resolve=>setTimeout(resolve,260));
  goStep('anim');
  _setAutoProcessing('render',false);
}

function _appendAutoRevisionChatMessage(role,text,{pending=false}={}){
  const messages=document.getElementById('autoRevisionChatMessages');
  if(!messages) return null;
  const item=document.createElement('div');
  item.className=`auto-revision-message ${role}`;
  if(pending) item.dataset.pending='true';
  const sender=document.createElement('span');
  sender.className='auto-revision-sender';
  sender.textContent=role==='user'?'USER':'AI';
  const bubble=document.createElement('div');
  bubble.className='auto-revision-bubble';
  if(pending){
    bubble.append(document.createTextNode('Revising trajectory'));
    const dots=document.createElement('span');
    dots.className='auto-revision-typing';
    dots.setAttribute('aria-hidden','true');
    dots.innerHTML='<i></i><i></i><i></i>';
    bubble.append(dots);
  }else{
    bubble.textContent=String(text||'');
  }
  item.append(sender,bubble);
  messages.append(item);
  requestAnimationFrame(()=>{messages.scrollTop=messages.scrollHeight;});
  return item;
}

function _setAutoRevisionChatBusy(busy){
  autoRevisionChatBusy=!!busy;
  const input=document.getElementById('autoRevisionChatInput');
  const send=document.getElementById('autoRevisionChatSend');
  const messages=document.getElementById('autoRevisionChatMessages');
  if(input) input.disabled=autoRevisionChatBusy;
  if(send) send.disabled=autoRevisionChatBusy;
  if(messages) messages.setAttribute('aria-busy',String(autoRevisionChatBusy));
}

function openAutoRevisionChat(){
  if(autoReviewStage!=='trajectory'||autoAgentPhase!=='ready') return;
  const panel=document.getElementById('autoRevisionChatPanel');
  const messages=document.getElementById('autoRevisionChatMessages');
  const input=document.getElementById('autoRevisionChatInput');
  const revision=document.getElementById('autoRevisionChatRevision');
  if(!panel||!messages||!input) return;
  autoRevisionChatPreviousFocus=document.activeElement;
  messages.innerHTML='';
  const currentReasoning=autoTypedRationale||autoRationale||window.getStudyTrajectoryReasoning?.(fixtureName,trajectoryRevision)||'The current trajectory is ready for review.';
  _appendAutoRevisionChatMessage('ai',currentReasoning);
  if(revision) revision.textContent=`Trajectory revision ${trajectoryRevision}`;
  input.value='';
  _setAutoRevisionChatBusy(false);
  panel.hidden=false;
  panel.setAttribute('aria-hidden','false');
  document.getElementById('rightPanel')?.classList.add('revision-chat-open');
  requestAnimationFrame(()=>input.focus());
}

function closeAutoRevisionChat({restoreFocus=true}={}){
  const panel=document.getElementById('autoRevisionChatPanel');
  if(!panel) return;
  panel.hidden=true;
  panel.setAttribute('aria-hidden','true');
  document.getElementById('rightPanel')?.classList.remove('revision-chat-open');
  if(restoreFocus&&autoRevisionChatPreviousFocus?.isConnected) autoRevisionChatPreviousFocus.focus();
  autoRevisionChatPreviousFocus=null;
}

function handleAutoRevisionChatKeydown(event){
  if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){
    event.preventDefault();
    submitAutoRevisionChat();
  }
}

async function submitAutoRevisionChat(event){
  event?.preventDefault();
  if(autoRevisionChatBusy) return;
  const panel=document.getElementById('autoRevisionChatPanel');
  const input=document.getElementById('autoRevisionChatInput');
  if(!panel||panel.hidden||!input) return;
  const request=input.value.trim();
  if(!request){input.focus();return;}
  _appendAutoRevisionChatMessage('user',request);
  input.value='';
  _setAutoRevisionChatBusy(true);
  const pending=_appendAutoRevisionChatMessage('ai','',{pending:true});
  const result=await autoReviewRevise(request);
  pending?.remove();
  if(result?.ok){
    _appendAutoRevisionChatMessage('ai',autoTypedRationale||autoRationale||window.getStudyTrajectoryReasoning?.(fixtureName,trajectoryRevision)||'The trajectory revision is ready.');
    const revision=document.getElementById('autoRevisionChatRevision');
    if(revision) revision.textContent=`Trajectory revision ${trajectoryRevision}`;
  }else{
    _appendAutoRevisionChatMessage('ai',result?.message||'I could not produce another trajectory revision.');
  }
  _setAutoRevisionChatBusy(false);
  if(!panel.hidden) input.focus();
}

document.addEventListener('keydown',event=>{
  if(event.key==='Escape'&&!document.getElementById('autoRevisionChatPanel')?.hidden) closeAutoRevisionChat();
});

async function autoReviewRevise(requestOverride){
  const stage=autoReviewStage;
  if(!stage||autoProcessingStage||autoAgentPhase!=='ready') return {ok:false,message:'The AI result is not ready to revise yet.'};
  stopFramePlayback();
  if(stage==='trajectory'&&requestOverride===undefined){
    openAutoRevisionChat();
    return {ok:true,opened:true};
  }
  const request=typeof requestOverride==='string'?requestOverride.trim():(document.getElementById('autoReviewRequest')?.value||'').trim();
  if(stage==='objects'){
    objectRevision+=1;
    const feedback=request||'Reconsider the object grouping and segmentation, then produce a better result.';
    revisionRequests.push({stage:'objects',revision:objectRevision,request:feedback,timestamp:Date.now()});
    autoAcceptedObjects=false;
    autoObjectPresentationComplete=false;
    autoSemanticFixtureData=null;
    logEvent('auto_review_action',{action:'revise',mode:authorMode,sketch:fixtureName,caption:(document.getElementById('aiPrompt')?.value||'').trim(),stage,request:feedback,revision:objectRevision,timestamp:Date.now()});
    await _runControlledObjectsPresentation(feedback);
    const ok=autoReviewStage==='objects'&&autoAgentPhase==='ready';
    return {ok,message:ok?'':'I could not produce another object revision.'};
  }
  const nextRevision=trajectoryRevision+1;
  if(nextRevision>4){
    const message='No additional predefined revision is available.';
    toast(message,{critical:true});
    return {ok:false,message};
  }
  const historyItem={stage:'trajectory',fromRevision:trajectoryRevision,toRevision:nextRevision,request,timestamp:Date.now()};
  revisionRequests.push(historyItem);
  logEvent('auto_review_action',{action:'revise',mode:authorMode,sketch:fixtureName,caption:(document.getElementById('aiPrompt')?.value||'').trim(),fixture_revision:trajectoryRevision,...historyItem});
  await _prepareControlledTrajectory(nextRevision);
  const ok=autoReviewStage==='trajectory'&&autoAgentPhase==='ready'&&trajectoryRevision===nextRevision;
  return {ok,message:ok?'':'I could not produce another trajectory revision.'};
}

function _showRenderPreview(){
  renderStageState='preview';
  _hideFinalMedia();
  showMainCanvas();
  const footer=document.getElementById('rpFooter');if(footer) footer.hidden=false;
  setTool('select');
  seekFrame(frame);
  _syncPlaybackButtons();
}

function showControlledFinal(){
  const name=_renderFixtureName();
  if(!name) return;
  stopFramePlayback();
  _showFinalMedia({kind:'image',media:`/api/fixtures/${encodeURIComponent(name)}/final`});
  logEvent('auto_final_shown',{mode:authorMode,sketch:name,fixture_revision:trajectoryRevision,timestamp:Date.now()});
}

/* Both AUTO and MANUAL share this same controlled render-wait pipeline — there is no
   live backend render in this experiment, so both modes wait RENDER_WAIT_MS and then
   reveal the same predefined HQ_gif.gif for the active fixture. */
function renderCurrentStage(){
  if(document.body.dataset.stage!=='anim'||(renderPhase!=='preview'&&renderPhase!=='error')) return;
  stopFramePlayback();
  if(UI_TEST_MODE){
    _beginControlledRenderWait();
    return;
  }
  saveAll();
}

function _showRenderWaitOverlay(state,{label,sublabel}={}){
  const overlay=document.getElementById('renderWaitOverlay');
  if(!overlay) return;
  overlay.dataset.state=state;
  const labelEl=overlay.querySelector('.render-wait-label');
  const subEl=overlay.querySelector('.render-wait-sublabel');
  if(labelEl&&label!==undefined) labelEl.textContent=label;
  if(subEl&&sublabel!==undefined) subEl.textContent=sublabel;
  if(document.body.dataset.stage==='anim') overlay.hidden=false;
}
function _hideRenderWaitOverlay(){
  const overlay=document.getElementById('renderWaitOverlay'); if(overlay) overlay.hidden=true;
}

function _beginControlledRenderWait(){
  renderPhase='rendering';
  renderStageState='rendering';
  _updateRenderActionButton();
  const footer=document.getElementById('rpFooter'); if(footer) footer.hidden=true;
  _showRenderWaitOverlay('loading',{label:'Rendering your animation…',sublabel:'This may take about a minute.'});
  clearTimeout(_renderWaitTimer);
  _renderWaitTimer=setTimeout(_completeControlledRenderWait,UI_TEST_MODE?450:RENDER_WAIT_MS);
}

async function _completeControlledRenderWait(){
  _renderWaitTimer=null;
  const name=_renderFixtureName();
  const meta=name?_fixtureMeta(name):null;
  try{
    if(!name) throw new Error('No sketch is loaded to render.');
    // Only the final gif matters for Stage 5 — meta.available also requires semantic/trajectory_1
    // files, which are irrelevant here and can be empty for a fixture whose render is otherwise ready.
    if(!meta||!meta.final_path) throw new Error('The final animation is unavailable for this sketch.');
    await new Promise((resolve,reject)=>{
      const probe=new Image();
      probe.onload=()=>resolve();
      probe.onerror=()=>reject(new Error('The final animation could not be loaded.'));
      probe.src=`/api/fixtures/${encodeURIComponent(name)}/final`;
    });
  }catch(error){
    renderPhase='error';
    renderStageState='preview';
    _updateRenderActionButton();
    _showRenderWaitOverlay('error',{label:'Rendering failed',sublabel:error.message||'Please try again.'});
    logEvent('render_error',{mode:authorMode,sketch:name,message:String(error.message||error),timestamp:Date.now()});
    return;
  }
  renderPhase='complete';
  _updateRenderActionButton();
  _hideRenderWaitOverlay();
  if(document.body.dataset.stage==='anim'){
    showControlledFinal();
    const kicker=document.getElementById('workspaceKicker'),title=document.getElementById('workspaceTitle'),description=document.getElementById('workspaceDescription');
    if(kicker) kicker.textContent=RENDER_COMPLETE_COPY.kicker;
    if(title) title.textContent=RENDER_COMPLETE_COPY.title;
    if(description) description.textContent=RENDER_COMPLETE_COPY.description;
  }
}

/* ════════ Study simulation pipeline (§10-13) — no backend model calls ════════ */
async function runStudyPipeline(entry){
  if(!cur || !studySketchId) return;
  const id = studySketchId;
  if(entry==='segment'){
    // Objects stage — single prepared result, re-shown on every regenerate.
    while(true){
      await _applyProposedSegmentation(OSStudy.objectResult(id));
      switchRP('objects'); setStep('segment'); redraw();
      const decision = await openVerifyBar('objects',{regenCount:verifyState?.regenCount||0});
      if(decision==='accept'){ _settleProposed(); logEvent('verify_accept',{stage:'objects'}); break; }
      if(decision==='edit'){ _settleProposed(); switchRP('strokes'); setTool('assign'); logEvent('verify_edit',{stage:'objects'}); return; }
      // regenerate → same fixture (mode: single); counter still advances for the study log
      logEvent('verify_regenerate',{stage:'objects', feedback:(decision&&decision.regenerate)||''});
    }
  }
  // fall through to trajectory
  await _studyTrajectoryCheckpoint(id);
}
async function _studyTrajectoryCheckpoint(id){
  let regens=0;
  let res = OSStudy.nextTrajectory(id);          // consumes variant 0
  while(true){
    await _applyStudyTrajectory(res.data);
    setStep('traj'); switchRP('trajectory'); setTool('traj'); renderTF(); redraw();
    logEvent('trajectory_shown',{variant:res.index, exhausted:!!res.exhausted});
    const rb=document.getElementById('vbRegenBtn');
    const td = await openVerifyBar('trajectory',{regenCount:regens});
    if(rb && res.disableRegen) rb.disabled = true;
    if(td==='accept'){ _settleProposed(); logEvent('verify_accept',{stage:'trajectory',variant:res.index}); break; }
    if(td==='edit'){ _settleProposed(); logEvent('verify_edit',{stage:'trajectory',variant:res.index}); toast('Drag the waypoints to adjust the path'); break; }
    if(td && td.regenerate!==undefined){
      regens++;
      logEvent('verify_regenerate',{stage:'trajectory', feedback:td.regenerate, attempt:regens});
      res = OSStudy.nextTrajectory(id);
      continue;
    }
    break;
  }
}
async function _applyStudyTrajectory(d3){
  const defVar = curVarId||'default';
  for(const t of allTrajs.filter(t=>t._proposed)){ try{ await dbD('trajectories',t.id); }catch{} }
  allTrajs = allTrajs.filter(t=>!t._proposed);
  for(const [name,rawFrames] of Object.entries(d3.trajectories||{})){
    const obj = objects.find(o=>o.name.toLowerCase()===String(name).toLowerCase()); if(!obj) continue;
    const oldT = allTrajs.find(t=>t.objectId===obj.id && t.varId===defVar);
    if(oldT){ await dbD('trajectories',oldT.id); allTrajs=allTrajs.filter(t=>t.id!==oldT.id); }
    const frames=(rawFrames||[]).map((f,i)=>({w:(f.w||30),h:(f.h||30),cx:(f.cx||0),cy:(f.cy||0),frame:f.frame??i,x:0,y:0})).map(f=>({...f,x:f.cx-f.w/2,y:f.cy-f.h/2}));
    const nt={id:uid(),sketchId:cur.id,varId:defVar,objectId:obj.id,objectName:name,frames,_proposed:true};
    await dbP('trajectories',nt); allTrajs.push(nt);
  }
  trajs = curVarId ? allTrajs.filter(t=>t.varId===curVarId) : allTrajs;
  totalF = d3.total_frames||20;
  const fsEl=document.getElementById('fs'); if(fsEl) fsEl.max=totalF-1;
  buildTicks();
}

/* ════════ Simulated render (§13) ════════ */
async function runStudyRender(){
  const id = studySketchId || cur?.name;
  const secs = OSStudy.renderWaitSeconds();
  const ov=document.getElementById('renderOverlay'), fill=document.getElementById('roFill');
  document.getElementById('verifyBar').hidden=true;
  const wrap=document.querySelector('.canvas-wrap'); if(wrap) wrap.style.display='none';
  const viewport=document.getElementById('canvasViewport');if(viewport) viewport.style.display='none';
  ov.hidden=false; fill.style.width='0%';
  logEvent('render_start',{sketch:id, wait_s:secs});
  const t0=performance.now();
  await new Promise(res=>{
    const iv=setInterval(()=>{
      const p=Math.min(100,(performance.now()-t0)/(Math.max(secs,0.001)*1000)*100);
      fill.style.width=p.toFixed(1)+'%';
      if(p>=100){ clearInterval(iv); res(); }
    },100);
  });
  ov.hidden=true;
  _showFinalMedia(OSStudy.finalMedia(id));
  setStep('anim');
  logEvent('render_done',{sketch:id});
  openIntentRating();
}
function _showFinalMedia(m){
  renderStageState='rendered';
  stopFramePlayback();
  const viewport=document.getElementById('canvasViewport');if(viewport) viewport.style.display='none';
  const wrap=document.querySelector('.canvas-wrap');if(wrap) wrap.style.display='none';
  const footer=document.getElementById('rpFooter');if(footer) footer.hidden=true;
  const vid=document.getElementById('finalVideo');
  let img=document.getElementById('finalImg');
  const isVideo = m.kind==='video' || /\.(mp4|webm|mov)(\?|$)/i.test(m.media||'');
  if(isVideo){
    if(img) img.hidden=true;
    vid.src=m.media; vid.hidden=false; try{ vid.play(); }catch{}
  }else{
    if(!img){ img=document.createElement('img'); img.id='finalImg'; img.className='final-video'; vid.parentNode.insertBefore(img,vid); }
    vid.hidden=true; img.src=m.media; img.hidden=false;
  }
}
function openIntentRating(){ document.getElementById('intentRatingModal')?.classList.add('show'); }
function submitIntentRating(score){
  logEvent('intent_match',{score});
  document.getElementById('intentRatingModal')?.classList.remove('show');
  toast('Thanks — response recorded');
}

/* ════════ Researcher fixture panel (§14) ════════ */
async function devReloadFixtures(){
  if(!window.OSStudy){ toast('Study layer not loaded'); return; }
  await OSStudy.reload();
  renderSketchPicker();
  populateDevPanel();
  toast('Fixtures reloaded');
}
function devResetTrajPointer(){
  if(window.OSStudy && studySketchId){ OSStudy.resetPointer(studySketchId); populateDevPanel(); toast('Trajectory pointer reset'); }
}
function devSetRenderWait(v){ if(window.OSStudy) OSStudy.setRenderWaitSeconds(v); }
function devToggleStudyMode(on){ window.OSStudy?.setEnabled(on); toast('Reload the page to apply'); }
function showGenOverlay(label){
  const o=document.getElementById('genOverlay'); if(!o) return Promise.resolve();
  document.getElementById('genLabel').textContent=label||'Generating…';
  o.hidden=false;
  return new Promise(r=>setTimeout(r, 1200));   // brief cosmetic delay (§23)
}
function hideGenOverlay(){ const o=document.getElementById('genOverlay'); if(o) o.hidden=true; }

function redraw(){
  const c=document.getElementById('mc');
  if(!c._sc||!cur) return;
  const ctx=c.getContext('2d'),sc=c._sc,_ACC=_accentColor();
  const currentStage=document.body.dataset.stage;
  const isBlackPreviewStage=currentStage==='draw'||currentStage==='sketch';
  const onRenderStage=currentStage==='anim';
  const controlledStage=_controlledAutoActive()?_autoStageForStep(currentStage):null;
  const presentingObjects=controlledStage==='objects'&&autoReviewStage==='objects';
  const presentingTrajectory=controlledStage==='trajectory'&&autoReviewStage==='trajectory';
  const selSet=(controlledStage||onRenderStage)?null:(selObj?new Set(assigns.filter(a=>a.objectId===selObj).map(a=>a.strokeId)):null);
  const allowTrajectoryMotion=!isBlackPreviewStage&&(!_controlledAutoActive()||currentStage==='anim'||(presentingTrajectory&&autoTrajectoryVisible));

  ctx.clearRect(0,0,c.width,c.height);
  ctx.fillStyle='#fff';
  ctx.fillRect(0,0,c.width,c.height);
  const off={};
  if(allowTrajectoryMotion){
    for(const t of trajs){
      if(!t.frames?.length) continue;
      const f0=t.frames[0],fn=t.frames[Math.min(frame,t.frames.length-1)];
      off[t.objectId]={dx:(fn.cx-f0.cx)*sc,dy:(fn.cy-f0.cy)*sc};
    }
  }
  const isStrokesTab=document.getElementById('rp-strokes').classList.contains('act');
  const isObjectsTab=document.getElementById('rp-objects').classList.contains('act');
  for(const stroke of cur.strokes){
    const a=assigns.find(item=>item.strokeId===stroke.id);
    const obj=a?objects.find(item=>item.id===a.objectId):null;
    const isBg=obj?.isBackground,isCurSel=stroke.id===selStroke;
    let strokeColor=obj?obj.color:'#AAAAAA',lineWidth=2,alpha=1;
    if(isBlackPreviewStage){
      strokeColor='#111111';
      alpha=1;
      lineWidth=2;
    }else if(onRenderStage){
      // Stage 5 preview: every object/stroke group stays visible in its assigned color, no selection emphasis.
    }else if(presentingObjects){
      const revealed=!!obj&&autoVisibleObjectIds.has(obj.id);
      strokeColor=revealed?obj.color:'#8E8E95';
      alpha=revealed?(autoObjectRevealAlpha.get(obj.id)??1):.48;
      lineWidth=2;
    }else if(isStrokesTab){
      if(isCurSel){alpha=1;lineWidth=3;}
      else{strokeColor='#CCCCCC';alpha=.5;}
    }else{
      const inSel=selSet?selSet.has(stroke.id):false;
      alpha=selSet?(inSel?1:.1):1;
      lineWidth=isCurSel?3:(inSel?2.5:2);
      if(isCurSel) strokeColor='#222';
      if(isObjectsTab&&!obj&&!isCurSel){strokeColor='#666666';alpha=Math.max(alpha,.9);lineWidth=Math.max(lineWidth,2.2);}
    }
    ctx.save();
    ctx.globalAlpha=alpha;
    if(a&&!isBg&&off[a.objectId]) ctx.translate(off[a.objectId].dx,off[a.objectId].dy);
    const path=scalePath(stroke.d,sc);
    const proposed=obj&&obj._proposed;
    const manuallySelected=strokeSel&&strokeSel.has(stroke.id);
    const recent=recentlyAssignedStrokeIds.has(stroke.id);
    if(manuallySelected||recent){
      ctx.save();ctx.globalAlpha=recent ? .5 : .35;ctx.strokeStyle=recent?(obj?.color||_ACC):_ACC;
      ctx.lineWidth=lineWidth+5;ctx.lineCap='round';ctx.lineJoin='round';ctx.stroke(path);ctx.restore();
    }
    ctx.lineWidth=lineWidth;
    ctx.strokeStyle=isBlackPreviewStage?'#111111':(proposed?_ACC:(manuallySelected?_ACC:strokeColor));
    ctx.lineCap='round';ctx.lineJoin='round';
    if(proposed&&!isBlackPreviewStage) ctx.setLineDash([6,4]);
    ctx.stroke(path);
    if(proposed&&!isBlackPreviewStage) ctx.setLineDash([]);
    if(isCurSel&&!isStrokesTab&&!presentingObjects&&!onRenderStage){
      ctx.strokeStyle=proposed?_ACC:(obj?obj.color:'#AAA');ctx.lineWidth=1.8;ctx.stroke(path);
    }
    ctx.restore();
  }
  if(tool==='traj'&&!isStrokesTab){
    if(presentingTrajectory&&autoTrajectoryVisible){
      trajs.forEach(trajectory=>drawTrajPath(ctx,trajectory,sc,autoTrajectoryPathAlpha));
    }else if(selObj&&!presentingTrajectory){
      const trajectory=trajs.find(item=>item.objectId===selObj);
      if(trajectory) drawTrajPath(ctx,trajectory,sc);
    }
  }
  if(isBoxSelecting){
    ctx.save();
    const rx=Math.min(boxStart.x,boxCur.x)*sc,ry=Math.min(boxStart.y,boxCur.y)*sc;
    const rw=Math.abs(boxCur.x-boxStart.x)*sc,rh=Math.abs(boxCur.y-boxStart.y)*sc;
    ctx.globalAlpha=.08;ctx.fillStyle=_ACC;ctx.beginPath();ctx.roundRect(rx,ry,rw,rh,4);ctx.fill();
    ctx.globalAlpha=1;ctx.strokeStyle=_ACC;ctx.lineWidth=1.5;ctx.beginPath();ctx.roundRect(rx,ry,rw,rh,4);ctx.stroke();ctx.restore();
  }
  document.getElementById('frameBadge').textContent=`Frame ${frame+1}`;
}
function scalePath(d,sc){return new Path2D(d.replace(/(-?[\d]*\.?[\d]+)/g,n=>+(+n*sc).toFixed(3)));}
function drawTrajPath(ctx,t,sc,opacity=1){if(!t.frames||t.frames.length<2) return;ctx.save();ctx.globalAlpha=Math.max(0,Math.min(1,opacity));ctx.setLineDash([4,4]);ctx.strokeStyle=t._proposed?_accentColor():'rgba(255,193,7,0.6)';ctx.lineWidth=t._proposed?2.4:1.8;ctx.beginPath();t.frames.forEach(({cx,cy},i)=>{const x=cx*sc,y=cy*sc;i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);});ctx.stroke();ctx.setLineDash([]);t.frames.forEach(({cx,cy,frame:fi,isKeyframe})=>{ctx.beginPath();const radius=fi===frame?6:(isKeyframe?5:3.5);ctx.arc(cx*sc,cy*sc,radius,0,Math.PI*2);ctx.fillStyle=fi===frame?'#4CAF50':(isKeyframe?'#FF7043':'rgba(255,193,7,0.8)');ctx.strokeStyle='#fff';ctx.lineWidth=1.5;ctx.fill();ctx.stroke();});ctx.restore();}
function pickStroke(px,py){if(!cur) return null;const c=document.getElementById('mc'),sc=c._sc||1;const oc=new OffscreenCanvas(c.width,c.height),oc2=oc.getContext('2d');for(const s of cur.strokes){oc2.clearRect(0,0,c.width,c.height);oc2.lineWidth=9;oc2.stroke(scalePath(s.d,sc));try{const px2=Math.round(Math.max(0,Math.min(px,c.width-1))),py2=Math.round(Math.max(0,Math.min(py,c.height-1)));if(oc2.getImageData(px2,py2,1,1).data[3]>30) return s;}catch(e){}}return null;}
function screenToCanvasPoint(e,canvas=document.getElementById('mc')){
  const rect=canvas.getBoundingClientRect(),sc=canvas._sc||1;
  return {
    x:((e.clientX-rect.left)*canvas.width/rect.width)/sc,
    y:((e.clientY-rect.top)*canvas.height/rect.height)/sc
  };
}
document.getElementById('mc').addEventListener('click',e=>{if(_wpDragMoved||!cur||skipNextClick) return;const sc=e.currentTarget._sc||1,point=screenToCanvasPoint(e,e.currentTarget);const x=point.x*sc,y=point.y*sc;
  // §22 — Manual object construction: click strokes to multi-select, then assign via the chip.
  if(authorMode==='manual'&&_onObjectsStage()&&tool==='select'){
    const hit=pickStroke(x,y);
    if(hit){ strokeSel.has(hit.id)?strokeSel.delete(hit.id):strokeSel.add(hit.id); showAssignChip(); syncReassignPanelFromSelection(); renderSGrid(); redraw(); }
    else { clearStrokeSelection(); }
    return;
  }
  if(tool==='traj'&&selObj){const sc=e.currentTarget._sc||1,t=trajs.find(t=>t.objectId===selObj);if(t?.frames){for(const wp of t.frames){if(Math.hypot(x-wp.cx*sc,y-wp.cy*sc)<=12){manualSeekFrame(wp.frame);return;}}}}const s=pickStroke(x,y);if(tool==='select'||tool==='traj'){selStroke=s?.id??null;if(s){const a=assigns.find(a=>a.strokeId===s.id);const o=a?objects.find(ob=>ob.id===a.objectId):null;selObj=o?o.id:null;renderObjList();renderTF();populateRtgt();document.getElementById('reassignPanel').classList.add('show');toast(`Stroke ${s.id} → ${o?o.name:'bg'}`);}else document.getElementById('reassignPanel').classList.remove('show');renderSGrid();redraw();}else if(tool==='assign'){if(!selObj){toast('Select an object');return;}if(s) toggleAssign(s.id);}});

// §22 — double-click a trajectory waypoint to remove its keyframe (return it to interpolation)
document.getElementById('mc').addEventListener('dblclick',e=>{
  if(_controlledAutoActive()||tool!=='traj'||!selObj||!cur) return;
  const c=e.currentTarget,sc=c._sc||1,point=screenToCanvasPoint(e,c);
  const x=point.x*sc,y=point.y*sc;
  const t=trajs.find(t=>t.objectId===selObj); if(!t?.frames) return;
  for(const wp of t.frames){
    if(Math.hypot(x-wp.cx*sc,y-wp.cy*sc)<=12){
      if(wp.isKeyframe && wp.frame!==0){ toggleKeyframe(wp.frame); logEvent('waypoint_remove',{frame:wp.frame}); }
      return;
    }
  }
});
(()=>{
  const mc=document.getElementById('mc');
  const xy=e=>{const p=screenToCanvasPoint(e,mc),sc=mc._sc||1;return[p.x*sc,p.y*sc];};

  mc.addEventListener('pointerdown',e=>{
    if(!cur) return;
    if(_controlledAutoActive()) return;
    const [px,py]=xy(e);
    const sc=mc._sc||1;

    // 1. Xử lý cho việc kéo thả Waypoint (Logic cũ)
    if(tool==='traj'&&selObj){
      const t=trajs.find(t=>t.objectId===selObj);
      if(t?.frames){
        const wp=t.frames[Math.min(frame,t.frames.length-1)];
        if(Math.hypot(px-wp.cx*sc,py-wp.cy*sc)<=12){
          isDraggingWP=true;
          _wpDragMoved=false;
          mc.setPointerCapture(e.pointerId);
          e.preventDefault();
          return;
        }
      }
    }

    // 2. Xử lý bắt đầu kéo vùng chọn (Box Selection)
    if(tool==='assign'&&selObj&&_onObjectsStage()){
      isBoxSelecting=true;
      boxStart.x=px/sc;
      boxStart.y=py/sc;
      boxCur.x=px/sc;
      boxCur.y=py/sc;
      mc.setPointerCapture(e.pointerId);
      e.preventDefault();
    }
  });

  mc.addEventListener('pointermove',e=>{
    // Kéo waypoint
    if(isDraggingWP){
      const sc=mc._sc||1;
      const t=trajs.find(t=>t.objectId===selObj);
      if(!t?.frames) return;
      const wp=t.frames[Math.min(frame,t.frames.length-1)];
      const [px,py]=xy(e);
      const cx=px/sc,cy=py/sc;
      wp.cx=cx; wp.cy=cy; wp.x=cx-wp.w/2; wp.y=cy-wp.h/2;
      _wpDragMoved=true;
      document.getElementById('wpx').value=cx.toFixed(2);
      document.getElementById('wpy').value=cy.toFixed(2);
      redraw();
      e.preventDefault();
      return;
    }

    // Kéo vẽ vùng chọn
    if(isBoxSelecting){
      const [px,py]=xy(e);
      const sc=mc._sc||1;
      boxCur.x=px/sc;
      boxCur.y=py/sc;
      redraw();
      e.preventDefault();
    }
  });

  const end=async(e)=>{
    // Thả waypoint
    if(isDraggingWP){
      isDraggingWP=false;
      if(_wpDragMoved){
        const t=trajs.find(t=>t.objectId===selObj);
        if(t){
          // Đánh dấu frame vừa kéo là Keyframe và chạy nội suy
          const currentFrame=t.frames.find(f=>f.frame===frame);
          if(currentFrame) currentFrame.isKeyframe=true;
          interpolateTrajectory(t);

          await dbP('trajectories',t);
          renderTF();
        }
      }
      return;
    }

    // Thả vùng chọn
    if(isBoxSelecting){
      isBoxSelecting=false;
      if(mc.hasPointerCapture(e.pointerId)) mc.releasePointerCapture(e.pointerId);
      redraw();

      const minX=Math.min(boxStart.x,boxCur.x);
      const maxX=Math.max(boxStart.x,boxCur.x);
      const minY=Math.min(boxStart.y,boxCur.y);
      const maxY=Math.max(boxStart.y,boxCur.y);

      // Nếu kéo đủ rộng (lớn hơn 5px), tiến hành quét các strokes
      if(maxX-minX>5&&maxY-minY>5){
        skipNextClick=true; // Chặn sự kiện click lẻ ngay sau đó
        await assignStrokesInBox(minX,minY,maxX,maxY);
        setTimeout(()=>skipNextClick=false,150);
      }
      redraw();
    }
  };

  mc.addEventListener('pointerup',end);
  mc.addEventListener('pointercancel',end);
  mc.addEventListener('lostpointercapture',end);
})();
document.getElementById('canvasArea').addEventListener('dragover',e=>e.preventDefault());
document.getElementById('canvasArea').addEventListener('drop',e=>{e.preventDefault();handleFileUpload(e.dataTransfer.files);});
function updateObjectAssignmentStatus(){
  const status=document.getElementById('objectAssignmentStatus');
  const canvas=document.getElementById('mc');
  const obj=objects.find(o=>o.id===selObj);
  const active=!!obj&&tool==='assign'&&_onObjectsStage();
  if(status) status.hidden=!active;
  if(active){
    const name=document.getElementById('assignmentStatusName');
    const dot=document.getElementById('assignmentStatusDot');
    if(name) name.textContent=obj.name;
    if(dot) dot.style.background=obj.color;
  }
  canvas?.classList.toggle('region-selecting',active);
}
function setTool(t){tool=t;updateObjectAssignmentStatus();redraw();}
function exitRegionAssignment(){
  if(tool!=='assign') return;
  tool='select';selObj=null;isBoxSelecting=false;
  renderObjList();renderTF();updateObjectAssignmentStatus();redraw();
}
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&tool==='assign'){e.preventDefault();exitRegionAssignment();}
});

async function assignStrokesInBox(x1,y1,x2,y2){
  if(!cur||!selObj){
    toast('Please select an object first to assign multiple strokes');
    return;
  }
  const selectedIds=[];

  for(const stroke of cur.strokes){
    const sbox=getStrokeBBox(stroke);
    if(!sbox) continue;
    const centerX=(sbox.minX+sbox.maxX)/2;
    const centerY=(sbox.minY+sbox.maxY)/2;
    const centerInside=centerX>=x1&&centerX<=x2&&centerY>=y1&&centerY<=y2;

    if(centerInside){
      const prev=assigns.find(a=>a.strokeId===stroke.id);
      if(prev&&prev.objectId===selObj) continue;

      if(prev){
        await dbD('assignments',prev.id);
        assigns=assigns.filter(a=>a.id!==prev.id);
      }

      const na={id:uid(),sketchId:cur.id,strokeId:stroke.id,objectId:selObj};
      await dbP('assignments',na);
      assigns.push(na);
      selectedIds.push(stroke.id);
    }
  }

  if(selectedIds.length){
    recentlyAssignedStrokeIds=new Set(selectedIds);
    recentlyAssignedObjectId=selObj;
    renderObjList();
    renderSGrid();
    redraw();
    await recomputeBbox({silent:true});
    if(notificationsEnabled) toast(`Assigned ${selectedIds.length} strokes to object`);
    setTimeout(()=>{
      recentlyAssignedStrokeIds.clear();
      recentlyAssignedObjectId=null;
      document.querySelector('.ori.assignment-pulse')?.classList.remove('assignment-pulse');
      redraw();
    },360);
  }
}

function renderObjList(){
  const el=document.getElementById('objList'); if(!el) return;
  const cnts={};for(const a of assigns) cnts[a.objectId]=(cnts[a.objectId]||0)+1;
  const bgCnt=(cur?.strokes?.length||0)-new Set(assigns.map(a=>a.strokeId)).size;
  const controlledReveal=_controlledAutoActive()&&autoReviewStage==='objects'&&document.body.dataset.stage==='segment';
  const visibleObjects=controlledReveal?objects.filter(object=>autoVisibleObjectIds.has(object.id)):objects;
  let html=visibleObjects.map(o=>`<div class="ori ${o.id===selObj&&!controlledReveal?'act':''} ${o.id===recentlyAssignedObjectId?'assignment-pulse':''} ${o.id===autoNewlyRevealedObjectId?'auto-result-enter':''}" role="button" tabindex="0" aria-pressed="${o.id===selObj}" onclick="selObject('${o.id}')" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();selObject('${o.id}')}" ><span class="oswatch" style="background:${o.color}"></span><span class="oname" data-oid="${o.id}" ondblclick="startInlineRename('${o.id}', this)">${escapeHtml(o.name)}</span><span class="ocnt" aria-label="${cnts[o.id]||0} strokes">${cnts[o.id]||0}</span><button class="obj-edit" type="button" aria-label="Rename ${escapeHtml(o.name)}" onclick="event.stopPropagation();startInlineRenameById('${o.id}')"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" stroke-linejoin="miter"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4 12.5-12.5z"/></svg></button><button class="obj-del" type="button" aria-label="Remove ${escapeHtml(o.name)}" onclick="event.stopPropagation();deleteObject('${o.id}')"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="square" stroke-linejoin="miter"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/></svg></button></div>`).join('');
  if(!controlledReveal&&bgCnt>0) html+=`<div class="ori ${!selObj?'act':''}" role="button" tabindex="0" aria-pressed="${!selObj}" onclick="selObject(null)" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();selObject(null)}"><span class="oswatch" style="background:#CCCCCC"></span><span class="oname">Background</span><span class="ocnt bg" aria-label="${bgCnt} strokes">${bgCnt}</span></div>`;
  el.innerHTML=html||(controlledReveal?'':'<div class="empty">No objects yet<br><span>Select strokes on the canvas to begin.</span></div>');
  updateObjectAssignmentStatus();
  updateStageAvailability();
}
function selObject(id){selObj=id;if(_onObjectsStage()) tool=_controlledAutoActive()?'select':(id?'assign':'select');renderObjList();renderTF();if(id){populateRtgt();document.getElementById('reassignPanel').classList.toggle('show',!_controlledAutoActive());}updateObjectAssignmentStatus();redraw();}

// Render Arguments Modal Functions
let _currentGifUrl = null;

async function saveAll(){
  if(!cur){toast('No sketch selected');return;}
  // Manual mode never creates a prompt variant; the backend ignores prompt_id anyway.
  if(!curPromptId) curPromptId='default';

  // The Stage 5 Render click is the single authoring-timer stop point.
  _saveWorkflowTiming();
  logEvent('render_click',{});
  stopSession();

  // Save semantic + traj vào DB trước
  await dbP('sketches', cur);

  // Lưu tạm để dùng sau khi user nhấn Start Render
  window._pendingSaveAll = true;

  // Reset progress bar
  document.getElementById('raProgressWrap').style.display = 'none';
  document.getElementById('raProgressFill').style.width = '0%';
  document.getElementById('raProgressFill').style.background = 'var(--yellow-dark)';
  document.getElementById('raProgressPct').textContent = '0%';
  document.getElementById('raProgressLabel').textContent = 'Starting...';
  document.getElementById('raStartBtn').disabled = false;
  document.getElementById('raStartBtn').textContent = '▶ Start Render';
  document.getElementById('raCancelBtn').textContent = 'Cancel';

  document.getElementById('renderArgsModal').classList.add('show');
}

function _stageSemanticText(){
  return objects.filter(object=>!object.isBackground).map(object=>{
    const strokeIds=assigns.filter(item=>item.objectId===object.id).map(item=>item.strokeId).sort((a,b)=>a-b);
    return strokeIds.length?`${object.name}\t${strokeIds.join(',')}`:null;
  }).filter(Boolean).join('\n');
}
function _stageBboxText(){
  return objects.filter(object=>!object.isBackground).map(object=>{
    const box=getObjCenter(object.id);if(!box) return null;
    return `${object.name}\t[${(box.minX/TRAJ_SCALE).toFixed(2)},${(box.minY/TRAJ_SCALE).toFixed(2)},${(box.w/TRAJ_SCALE).toFixed(2)},${(box.h/TRAJ_SCALE).toFixed(2)}]`;
  }).filter(Boolean).join('\n');
}
function _stageTrajectoryText(){
  return trajs.map(trajectory=>{
    const object=objects.find(item=>item.id===trajectory.objectId);if(!object||!trajectory.frames?.length) return null;
    const dx=trajectory.snapOffsetX||0,dy=trajectory.snapOffsetY||0;
    const frames=trajectory.frames.map(frame=>`[${((frame.cx-dx-frame.w/2)/TRAJ_SCALE).toFixed(2)},${((frame.cy-dy-frame.h/2)/TRAJ_SCALE).toFixed(2)},${(frame.w/TRAJ_SCALE).toFixed(2)},${(frame.h/TRAJ_SCALE).toFixed(2)}]`).join(',');
    return `${object.name}\t${frames}`;
  }).filter(Boolean).join('\n');
}
function _stageDecompText(promptText){
  const rows=prompts.map(item=>{
    const names=(item.objectIds||[]).map(id=>objects.find(object=>object.id===id)?.name).filter(Boolean);
    return names.length&&item.text?`${item.text}\t${names.join(',')}`:null;
  }).filter(Boolean);
  if(rows.length) return rows.join('\n');
  const names=objects.filter(object=>!object.isBackground).map(object=>object.name);
  return `${promptText}\t${names.join(',')}`;
}

async function confirmRender() {
  if (!cur) return; // Đảm bảo đã có sketch

  // 1. Lấy dữ liệu từ các input của cửa sổ Render Arguments
  const numIter       = +document.getElementById('raNumIter').value        || 500;
  const numFrames     = +document.getElementById('raNumFrames').value      || 20;

  // Xử lý linh hoạt cho cả luồng chạy từ "Auto" và "Chạy tay"
  const sketchNameToUse = cur.name;
  const promptToUse = document.getElementById('aiPrompt').value.trim() || cur.name;

  const btn = document.getElementById('raStartBtn');
  btn.disabled = true;
  btn.textContent = 'Running...';
  document.getElementById('raCancelBtn').textContent = 'Close';

  // 2. Hiện Progress bar (Chỉ có thanh màu chạy, KHÔNG CÓ CHỮ)
  const progWrap  = document.getElementById('raProgressWrap');
  const progFill  = document.getElementById('raProgressFill');
  
  progWrap.style.display = 'block';
  progFill.style.width = '0%';
  progFill.style.background = 'var(--yellow-dark)';

  try {
    const fd = new FormData();
    fd.append('sketch_name',     sketchNameToUse);
    fd.append('caption',         promptToUse);
    fd.append('num_iter',        numIter);
    fd.append('num_frames',      numFrames);
    fd.append('decomp_data',     _stageDecompText(promptToUse));
    fd.append('semantic_data',   _stageSemanticText());
    fd.append('bbox_data',       _stageBboxText());
    fd.append('traj_data',       _stageTrajectoryText());

    const resp = await fetch('/api/animate', { method: 'POST', body: fd });
    const data = await resp.json();
    
    if (!resp.ok) throw new Error(data.detail || data.msg || 'Animate failed');

    const jobId = data.job_id;
    toast(data.msg || 'Animation started!');
    if (typeof setStep === 'function') setStep('anim');

    // 3. Vòng lặp Poll progress liên tục cập nhật thanh bar
    if (jobId) {
      let done = false;
      let errorCount = 0;

      while (!done) {
        await new Promise(r => setTimeout(r, 1500)); // Đợi 1.5s mỗi lần hỏi server
        try {
          const pr = await fetch(`/api/animate_progress?job_id=${encodeURIComponent(jobId)}`);
          if (!pr.ok) throw new Error(`HTTP error! status: ${pr.status}`);
          
          const pd = await pr.json();
          errorCount = 0; 
          
          const pct = Math.max(0, Math.min(100, Math.round(pd.progress || 0)));
          
          // CHỈ cập nhật chiều dài thanh bar
          progFill.style.width = pct + '%';
          
          if (pd.done || pd.error || pct >= 100) {
            done = true;
            if (pd.error) {
              progFill.style.background = 'var(--red)';
              toast('Render error: ' + pd.error);
            } else {
              progFill.style.width = '100%';
              toast('Animation complete!');
              
              // 4. KHI XONG: Tắt modal hiện tại -> Mở modal Final Animation
              setTimeout(() => {
                document.getElementById('renderArgsModal').classList.remove('show');
                if (pd.gif_url) {
                   showCelebration(pd.gif_url);
                }
              }, 1000);
            }
          }
        } catch(pe) {
          errorCount++;
          if (errorCount >= 5) {
            done = true;
            throw new Error('Lost connection to server while polling progress.');
          }
        }
      }
    } else {
      document.getElementById('renderArgsModal').classList.remove('show');
    }
  } catch (err) {
    console.error('[confirmRender error]', err);
    toast(`Render failed: ${err.message}`);
    progFill.style.background = 'var(--red)';
  } finally {
    btn.disabled = false;
    btn.innerHTML = '▶ Start Render';
  }
}

// Reset current GIF URL before showing celebration state.
_currentGifUrl = "";

function showCelebration(gifUrl) {
  console.log('[showCelebration] called with:', gifUrl);
  _currentGifUrl = gifUrl;
  _showFinalMedia({kind:'image',media:gifUrl});
  
  // Update celebration modal with GIF
  const gifContainer = document.getElementById('celebrationGif');
  if(gifContainer) {
    gifContainer.innerHTML = `<img src="${gifUrl}" style="max-width:100%;max-height:300px;border-radius:6px;object-fit:contain;" alt="Generated animation">`;
  }
  
  // Show celebration modal explicitly
  const modal = document.getElementById('renderCelebrationModal');
  if(modal) {
    modal.classList.add('show');
    modal.style.display = 'flex'; // Force display just in case CSS fails
  } else {
    console.error('[showCelebration] Modal element not found!');
  }
}

function downloadCelebrationGif() {
  if (!_currentGifUrl) return;
  
  // Tạo thẻ <a> ảo để ép trình duyệt tải file
  const a = document.createElement('a');
  a.href = _currentGifUrl;
  
  // Đặt tên file tải về (dùng tên sketch nếu có, hoặc tên mặc định)
  const fileName = (typeof tpSketchName !== 'undefined' && tpSketchName) ? tpSketchName : "omniscribble";
  a.download = fileName + "_animation.gif";
  
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

function closeCelebration() {
  const modal = document.getElementById('renderCelebrationModal');
  if (modal) {
    // Xóa class 'show' (để chạy animation ẩn nếu có)
    modal.classList.remove('show');
    // Cực kỳ quan trọng: Gỡ bỏ 'display: flex' đã được set cứng lúc mở
    modal.style.display = 'none'; 
  }
  
  // Reset lại ảnh GIF thành chữ Loading cho lần tiếp theo
  const gifContainer = document.getElementById('celebrationGif');
  if (gifContainer) {
    gifContainer.innerHTML = '<div style="color:var(--txt3)">Loading animation...</div>';
  }

  // Reset đường dẫn GIF
  _currentGifUrl = null;
}

function showObjectCreateForm(){
  if(!cur){toast('Load sketch first');return;}
  const form=document.getElementById('objectCreateForm');
  const trigger=document.getElementById('showObjectCreateBtn');
  const input=document.getElementById('newObjectName');
  const error=document.getElementById('objectCreateError');
  if(form) form.hidden=false;if(trigger) trigger.hidden=true;
  if(error) error.textContent='';if(input){input.value='';requestAnimationFrame(()=>input.focus());}
}
function hideObjectCreateForm(){
  const form=document.getElementById('objectCreateForm');
  const trigger=document.getElementById('showObjectCreateBtn');
  const error=document.getElementById('objectCreateError');
  if(form) form.hidden=true;if(trigger) trigger.hidden=false;if(error) error.textContent='';
}
async function submitObjectCreate(event){
  event?.preventDefault();
  const input=document.getElementById('newObjectName');
  const error=document.getElementById('objectCreateError');
  const name=(input?.value||'').trim();
  if(!name){if(error) error.textContent='Enter an object name.';input?.focus();return;}
  if(objects.some(o=>o.name.trim().toLowerCase()===name.toLowerCase())){if(error) error.textContent='Use a unique object name.';input?.select();return;}
  await createObject(name,{enterAssign:true});
  hideObjectCreateForm();
}
async function createObject(requestedName,opts={}){
  if(!cur){toast('Load sketch first');return null;}
  let name=typeof requestedName==='string'?requestedName.trim():'';
  if(!name){let n=objects.length+1;name=`object_${n}`;const ex=new Set(objects.map(o=>o.name.toLowerCase()));while(ex.has(name.toLowerCase())) name=`object_${++n}`;}
  if(objects.some(o=>o.name.toLowerCase()===name.toLowerCase())){toast('Name exists');return null;}
  const oid='obj_'+uid();
  const usedColors=new Set(objects.map(o=>String(o.color).toLowerCase()));
  const color=COLS.find(c=>!usedColors.has(c.toLowerCase()))||COLS[objects.length%COLS.length];
  await dbP('assignments',{id:'meta_'+oid,sketchId:cur.id,_type:'ometa',objectId:oid,name,color,isBackground:false});
  objects.push({id:oid,name,color,isBackground:false,sketchId:cur.id});
  selObj=oid;
  if(opts.enterAssign!==false) tool='assign';
  renderObjList();populateRtgt();renderSGrid();renderTF();updateObjectAssignmentStatus();redraw();toast(`Created: ${name}`);
  return oid;
}
async function deleteObject(objectId){
  if(!cur) return;
  const obj=objects.find(o=>o.id===objectId);if(!obj) return;
  const assignedCount=assigns.filter(a=>a.objectId===objectId).length;
  if(assignedCount&&!confirm(translateUiString(`Remove “${obj.name}”? Its ${assignedCount} stroke${assignedCount===1?'':'s'} will return to the background.`))) return;
  for(const a of assigns.filter(a=>a.objectId===objectId)) await dbD('assignments',a.id);
  assigns=assigns.filter(a=>a.objectId!==objectId);
  await dbD('assignments','meta_'+objectId);
  const td=allTrajs.filter(t=>t.objectId===objectId);for(const t of td) await dbD('trajectories',t.id);
  allTrajs=allTrajs.filter(t=>t.objectId!==objectId);trajs=trajs.filter(t=>t.objectId!==objectId);
  for(const p of prompts){if(!(p.objectIds||[]).includes(objectId)) continue;p.objectIds=p.objectIds.filter(id=>id!==objectId);await dbP('prompts',p);}
  objects=objects.filter(o=>o.id!==objectId);
  if(selObj===objectId){selObj=null;if(tool==='assign') tool='select';}
  renderObjList();renderPList();renderTF();renderSGrid();updateObjectAssignmentStatus();redraw();toast(`Removed: ${obj.name}`);
}
async function renameObject(objectId,newName){
  if(!cur||typeof newName!=='string') return;
  const obj=objects.find(o=>o.id===objectId);if(!obj) return;
  newName=newName.trim();if(!newName) return;
  if(objects.find(o=>o.id!==objectId&&o.name.toLowerCase()===newName.toLowerCase())){toast('Name exists');return;}
  obj.name=newName;
  const meta=await dbG('assignments','meta_'+objectId);if(meta){meta.name=newName;await dbP('assignments',meta);}
  for(const t of allTrajs.filter(t=>t.objectId===objectId)){t.objectName=newName;await dbP('trajectories',t);}
  renderObjList();renderTF();renderPList();updateObjectAssignmentStatus();redraw();toast(`Renamed → ${newName}`);
}
function startInlineRenameById(objectId){const el=document.querySelector(`.oname[data-oid="${objectId}"]`);if(!el){toast('Object label not found');return;}startInlineRename(objectId,el);}
function startInlineRename(objectId, el) {
  if(!el) return;
  if(el.querySelector('input.oname-edit')) return;
  const old=(el.textContent||'').trim();
  const input=document.createElement('input');
  input.type='text';
  input.className='oname-edit';
  input.value=old;
  el.textContent='';
  el.appendChild(input);
  input.focus();
  input.select();
  let done=false;
  const finish=async(save)=>{if(done) return;done=true;const next=input.value.trim();if(input.parentElement===el) el.removeChild(input);el.textContent=old;if(!save||!next||next===old) return;await renameObject(objectId,next);};
  input.addEventListener('click',e=>e.stopPropagation());
  input.addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();finish(true);}else if(e.key==='Escape'){e.preventDefault();finish(false);}});
  input.addEventListener('blur',()=>finish(true));
}
function populateRtgt(){document.getElementById('rtgt').innerHTML=objects.map(o=>`<option value="${o.id}" ${o.id===selObj?'selected':''}>${o.name}</option>`).join('')+'<option value="__bg__">background</option>';}
async function doReassign(){if(selStroke===null){toast('Select a stroke');return;}const tgt=document.getElementById('rtgt').value;const prev=assigns.find(a=>a.strokeId===selStroke);if(prev){await dbD('assignments',prev.id);assigns=assigns.filter(a=>a.id!==prev.id);}if(tgt!=='__bg__'){const na={id:uid(),sketchId:cur.id,strokeId:selStroke,objectId:tgt};await dbP('assignments',na);assigns.push(na);}renderObjList();renderSGrid();redraw();await recomputeBbox({silent:true});toast(tgt==='__bg__'?`Stroke ${selStroke} → bg`:`Stroke ${selStroke} → ${objects.find(o=>o.id===tgt)?.name}`);}
async function doMarkBG(){if(selStroke===null){toast('Select a stroke');return;}const prev=assigns.find(a=>a.strokeId===selStroke);if(prev){await dbD('assignments',prev.id);assigns=assigns.filter(a=>a.id!==prev.id);}renderObjList();renderSGrid();redraw();await recomputeBbox({silent:true});toast(`Stroke ${selStroke} → background`);}
async function toggleAssign(sid){const ex=assigns.find(a=>a.strokeId===sid&&a.objectId===selObj);if(ex){await dbD('assignments',ex.id);assigns=assigns.filter(a=>a.id!==ex.id);}else{const prev=assigns.find(a=>a.strokeId===sid);if(prev){await dbD('assignments',prev.id);assigns=assigns.filter(a=>a.id!==prev.id);}const na={id:uid(),sketchId:cur.id,strokeId:sid,objectId:selObj};await dbP('assignments',na);assigns.push(na);}renderObjList();renderSGrid();redraw();await recomputeBbox({silent:true});}

function _readableTileText(hex){
  const value=String(hex||'').replace('#','');
  if(!/^[0-9a-f]{6}$/i.test(value)) return '#fff';
  const rgb=[0,2,4].map(i=>parseInt(value.slice(i,i+2),16)/255).map(c=>c<=.03928?c/12.92:Math.pow((c+.055)/1.055,2.4));
  const luminance=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2];
  return luminance>.18?'#171719':'#fff';
}
function renderSGrid(){
  const grid=document.getElementById('sgrid');
  const count=document.getElementById('strokeGridCount');
  if(!grid) return;
  if(!cur){grid.innerHTML='';if(count) count.textContent='';return;}
  if(count) count.textContent=`${cur.strokes.length} total`;
  const hasSelection=strokeSel.size>0;
  grid.innerHTML=cur.strokes.map(s=>{
    const a=assigns.find(a=>a.strokeId===s.id);
    const o=a?objects.find(ob=>ob.id===a.objectId):null;
    const selected=strokeSel.has(s.id);
    const dimmed=hasSelection&&!selected;
    const style=o?`--stroke-color:${o.color};--stroke-text:${_readableTileText(o.color)}`:'';
    return `<button type="button" class="schip ${o?'assigned':''} ${selected?'selected':''} ${dimmed?'dimmed':''}" style="${style}" onclick="pickFromGrid(${s.id})" aria-pressed="${selected}" title="${escapeHtml(o?o.name:'Background')}">${s.id}</button>`;
  }).join('');
}
function pickFromGrid(id){
  strokeSel.has(id)?strokeSel.delete(id):strokeSel.add(id);
  showAssignChip();
  syncReassignPanelFromSelection();
  renderSGrid();
  redraw();
}

function getStrokeBBox(stroke){if(!stroke?.d) return null;try{const svgNS='http://www.w3.org/2000/svg',svg=document.createElementNS(svgNS,'svg');svg.setAttribute('width','0');svg.setAttribute('height','0');svg.setAttribute('style','position:absolute;left:-99999px;top:-99999px;opacity:0;pointer-events:none');const path=document.createElementNS(svgNS,'path');path.setAttribute('d',stroke.d);svg.appendChild(path);document.body.appendChild(svg);const b=path.getBBox();svg.remove();if(Number.isFinite(b.x)&&Number.isFinite(b.width)) return{minX:b.x,minY:b.y,maxX:b.x+b.width,maxY:b.y+b.height};}catch(e){}const nums=stroke.d.match(/-?(?:\d*\.\d+|\d+)(?:e[-+]?\d+)?/gi);if(!nums||nums.length<2) return null;let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity;for(let i=0;i<nums.length-1;i+=2){const x=+nums[i],y=+nums[i+1];if(!isFinite(x)||!isFinite(y)) continue;if(x<minX)minX=x;if(y<minY)minY=y;if(x>maxX)maxX=x;if(y>maxY)maxY=y;}return minX===Infinity?null:{minX,minY,maxX,maxY};}
function getObjCenter(objId){if(!cur) return null;const strokes=cur.strokes.filter(s=>assigns.some(a=>a.strokeId===s.id&&a.objectId===objId));if(!strokes.length) return null;let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity;strokes.forEach(s=>{const b=getStrokeBBox(s);if(!b) return;if(b.minX<minX)minX=b.minX;if(b.maxX>maxX)maxX=b.maxX;if(b.minY<minY)minY=b.minY;if(b.maxY>maxY)maxY=b.maxY;});return minX===Infinity?null:{cx:(minX+maxX)/2,cy:(minY+maxY)/2,w:maxX-minX,h:maxY-minY,minX,minY,maxX,maxY};}
async function autoAlignTraj(){if(!selObj) return;const center=getObjCenter(selObj);if(!center){toast('No strokes!');return;}const t=trajs.find(t=>t.objectId===selObj);if(!t?.frames?.length) return;const dx=center.cx-t.frames[0].cx,dy=center.cy-t.frames[0].cy;t.frames.forEach(f=>{f.cx+=dx;f.cy+=dy;f.x+=dx;f.y+=dy;});t.snapOffsetX=(t.snapOffsetX||0)+dx;t.snapOffsetY=(t.snapOffsetY||0)+dy;await dbP('trajectories',t);renderTF();redraw();toast('Trajectory snapped');}
function renderTF(){
  updateStageAvailability();
  const object=objects.find(item=>item.id===selObj);
  const name=document.getElementById('toname');if(name) name.textContent=object?object.name:'';
  const objectSelect=document.getElementById('trajObjSelect');
  if(objectSelect){
    objectSelect.innerHTML='<option value="__none__">— select an object —</option>'+objects.filter(item=>!item.isBackground).map(item=>`<option value="${item.id}" ${item.id===selObj?'selected':''}>${escapeHtml(item.name)}</option>`).join('');
  }
  const trajectory=trajs.find(item=>item.objectId===selObj);
  const list=document.getElementById('tflist');
  const editPanel=document.querySelector('#trajectoryResultContent > .traj-edit-bottom');
  const framePanel=document.querySelector('#trajectoryResultContent > .trajectory-frame-control');
  if(!trajectory?.frames){
    list.innerHTML=`<section class="trajectory-empty-state"><span>Trajectory</span><p>No trajectory data</p><button class="trajectory-create-button" type="button" onclick="initTraj()">Create trajectory</button></section>`;
    if(editPanel) editPanel.hidden=true;
    if(framePanel) framePanel.hidden=true;
    document.getElementById('wpx').value='';document.getElementById('wpy').value='';
    return;
  }
  if(editPanel) editPanel.hidden=false;
  if(framePanel) framePanel.hidden=false;
  list.innerHTML=trajectory.frames.map(item=>`<div class="tfrow ${item.frame===frame?'cur':''}" onclick="manualSeekFrame(${item.frame})"><span class="tf">${item.frame+1}</span><span class="txy" style="${item.isKeyframe?'color:var(--mode-primary); font-weight:700;':''}">(${item.cx.toFixed(1)},${item.cy.toFixed(1)})</span><span style="font-family:var(--font-mono);font-size:10px;color:var(--txt3);flex:1;text-align:center">${(item.w||0).toFixed(0)}×${(item.h||0).toFixed(0)}</span><button onclick="event.stopPropagation(); toggleKeyframe(${item.frame})" style="background:transparent; border:none; cursor:pointer; font-size:14px; opacity:${item.isKeyframe?'1':'0.2'}" title="Toggle Keyframe">◆</button></div>`).join('');
  const current=trajectory.frames.find(item=>item.frame===frame);
  if(current){document.getElementById('wpx').value=current.cx.toFixed(2);document.getElementById('wpy').value=current.cy.toFixed(2);}
}
async function initTraj(){if(!selObj||!cur) return;const o=objects.find(o=>o.id===selObj);const bounds=getObjCenter(selObj);const startX=bounds?bounds.cx:cur.canvasW/2,startY=bounds?bounds.cy:cur.canvasH/2;const frames=[];for(let i=0;i<totalF;i++) frames.push({x:startX-25,y:startY-25,w:50,h:50,cx:startX,cy:startY,frame:i});const nt={id:uid(),sketchId:cur.id,objectId:selObj,objectName:o.name,frames};await dbP('trajectories',nt);trajs.push(nt);allTrajs.push(nt);renderTF();redraw();}
async function resetTrajectoryForObject(){
  if(!selObj){toast('Select an object first');return;}
  const t=trajs.find(t=>t.objectId===selObj);
  if(!t?.frames?.length){toast('No trajectory to reset');return;}

  const center=getObjCenter(selObj);
  const startX=center?center.cx:(cur?.canvasW||512)/2;
  const startY=center?center.cy:(cur?.canvasH||512)/2;
  const baseW=t.frames[0].w||50;
  const baseH=t.frames[0].h||50;

  for(let i=0;i<t.frames.length;i++){
    const f=t.frames[i];
    f.w=baseW;
    f.h=baseH;
    f.cx=startX;
    f.cy=startY;
    f.x=startX-baseW/2;
    f.y=startY-baseH/2;
    f.isKeyframe=(i===0);
  }

  await dbP('trajectories',t);
  renderTF();
  redraw();
  toast('Trajectory reset for selected object');
}
function interpolateTrajectory(t){
  if(!t||!t.frames) return;

  // Lấy danh sách các keyframes đã được set
  let keyframes=t.frames.filter(f=>f.isKeyframe).sort((a,b)=>a.frame-b.frame);

  // Nếu chỉ có 1 keyframe, ghim frame đầu/cuối để tránh biến dạng toàn bộ quỹ đạo
  if(keyframes.length===1){
    if(!t.frames[0].isKeyframe){
      t.frames[0].isKeyframe=true;
      keyframes.push(t.frames[0]);
    }
    if(!t.frames[t.frames.length-1].isKeyframe){
      t.frames[t.frames.length-1].isKeyframe=true;
      keyframes.push(t.frames[t.frames.length-1]);
    }
    keyframes.sort((a,b)=>a.frame-b.frame);
  }

  if(keyframes.length<2) return;

  // Nội suy tuyến tính cho các khoảng giữa keyframe
  for(let i=0;i<keyframes.length-1;i++){
    const k1=keyframes[i];
    const k2=keyframes[i+1];
    const df=k2.frame-k1.frame;

    for(let f=k1.frame;f<=k2.frame;f++){
      const target=t.frames.find(fr=>fr.frame===f);
      if(!target||target.isKeyframe) continue;

      const ratio=df===0?0:(f-k1.frame)/df;
      target.cx=k1.cx+(k2.cx-k1.cx)*ratio;
      target.cy=k1.cy+(k2.cy-k1.cy)*ratio;
      target.x=target.cx-target.w/2;
      target.y=target.cy-target.h/2;
    }
  }

  // Các frame ngoài khoảng keyframe lấy vị trí từ keyframe gần nhất
  const firstK=keyframes[0];
  const lastK=keyframes[keyframes.length-1];
  t.frames.forEach(f=>{
    if(f.frame<firstK.frame&&!f.isKeyframe){
      f.cx=firstK.cx; f.cy=firstK.cy;
      f.x=firstK.cx-f.w/2; f.y=firstK.cy-f.h/2;
    }else if(f.frame>lastK.frame&&!f.isKeyframe){
      f.cx=lastK.cx; f.cy=lastK.cy;
      f.x=lastK.cx-f.w/2; f.y=lastK.cy-f.h/2;
    }
  });
}

async function toggleKeyframe(frameIndex){
  if(!selObj) return;
  const t=trajs.find(t=>t.objectId===selObj);
  if(!t) return;
  const f=t.frames.find(fr=>fr.frame===frameIndex);
  if(f){
    f.isKeyframe=!f.isKeyframe;
    interpolateTrajectory(t);
    await dbP('trajectories',t);
    renderTF();
    redraw();
  }
}

async function applyWP(){
  const t=trajs.find(t=>t.objectId===selObj);
  if(!t) return;
  const cx=+document.getElementById('wpx').value;
  const cy=+document.getElementById('wpy').value;
  const fi=Math.min(frame,t.frames.length-1);

  t.frames[fi].cx=cx;
  t.frames[fi].cy=cy;
  t.frames[fi].x=cx-t.frames[fi].w/2;
  t.frames[fi].y=cy-t.frames[fi].h/2;

  // Đánh dấu là keyframe và nội suy
  t.frames[fi].isKeyframe=true;
  interpolateTrajectory(t);

  await dbP('trajectories',t);
  renderTF();
  redraw();
  toast(`Frame ${frame} updated (Keyframe)`);
}

async function saveTrajectoryToProcessed(){
  try{
    if(!cur){toast('No sketch selected');return;}
    if(!Array.isArray(trajs)||!trajs.length){toast('No trajectory data');return;}

    // Keep the currently edited waypoint in sync before saving all trajectories.
    const tCur=trajs.find(t=>t.objectId===selObj);
    if(tCur?.frames?.length){
      const cx=Number(document.getElementById('wpx').value);
      const cy=Number(document.getElementById('wpy').value);
      if(Number.isFinite(cx)&&Number.isFinite(cy)){
        const fi=Math.min(frame,tCur.frames.length-1);
        tCur.frames[fi].cx=cx;
        tCur.frames[fi].cy=cy;
        tCur.frames[fi].x=cx-tCur.frames[fi].w/2;
        tCur.frames[fi].y=cy-tCur.frames[fi].h/2;
        tCur.frames[fi].isKeyframe=true;
        interpolateTrajectory(tCur);
        await dbP('trajectories',tCur);
      }
    }

    const trajectories={};
    for(const t of trajs){
      if(!t?.frames?.length) continue;
      const o=objects.find(o=>o.id===t.objectId);
      if(!o?.name) continue;
      const dx=t.snapOffsetX||0;
      const dy=t.snapOffsetY||0;
      trajectories[o.name]=t.frames
        .slice()
        .sort((a,b)=>(a.frame??0)-(b.frame??0))
        .map((f,i)=>({
          frame: f.frame??i,
          x:  Number((((f.cx-dx-f.w/2)/TRAJ_SCALE).toFixed(2))),
          y:  Number((((f.cy-dy-f.h/2)/TRAJ_SCALE).toFixed(2))),
          cx: Number((((f.cx-dx)/TRAJ_SCALE).toFixed(2))),
          cy: Number((((f.cy-dy)/TRAJ_SCALE).toFixed(2))),
          w:  Number(((f.w/TRAJ_SCALE).toFixed(2))),
          h:  Number(((f.h/TRAJ_SCALE).toFixed(2))),
        }));
    }

    if(!Object.keys(trajectories).length){
      toast('No trajectory data to save');
      return;
    }

    const promptId=(typeof curPromptId==='string'&&/^[A-Za-z0-9_-]+$/.test(curPromptId))?curPromptId:'default';
    const resp=await fetch('/api/save_traj',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({
        sketch_name:cur.name,
        prompt_id:promptId,
        source:'processed',
        trajectories,
      }),
    });
    const data=await resp.json().catch(()=>({}));
    if(!resp.ok){
      throw new Error(data?.detail||'Failed to save trajectory file');
    }

    renderTF();
    redraw();
    toast(`Saved trajectories to data/processed/${cur.name}/${cur.name}_traj.txt`);
  }catch(err){
    console.error('[saveTrajectoryToProcessed]',err);
    toast(`Save failed: ${err?.message||err}`);
  }
}

function _currentSemanticResult(){
  const semantic={};
  for(const object of objects.filter(item=>!item.isBackground)){
    const strokeIds=assigns
      .filter(assignment=>assignment.objectId===object.id)
      .map(assignment=>assignment.strokeId)
      .filter(Number.isInteger)
      .sort((a,b)=>a-b);
    if(strokeIds.length) semantic[object.name]=strokeIds;
  }
  return semantic;
}

function _currentTrajectoryResult(){
  const trajectories={};
  for(const trajectory of trajs){
    if(!trajectory?.frames?.length) continue;
    const object=objects.find(item=>item.id===trajectory.objectId);
    if(!object?.name) continue;
    const dx=trajectory.snapOffsetX||0;
    const dy=trajectory.snapOffsetY||0;
    trajectories[object.name]=trajectory.frames
      .slice()
      .sort((a,b)=>(a.frame??0)-(b.frame??0))
      .map((item,index)=>({
        frame:item.frame??index,
        cx:Number((((item.cx-dx)/TRAJ_SCALE).toFixed(2))),
        cy:Number((((item.cy-dy)/TRAJ_SCALE).toFixed(2))),
        w:Number(((item.w/TRAJ_SCALE).toFixed(2))),
        h:Number(((item.h/TRAJ_SCALE).toFixed(2))),
      }));
  }
  return trajectories;
}

async function saveResultsToProcessed(){
  const button=document.getElementById('saveResultsBtn');
  if(!cur){toast('No sketch selected',{critical:true});return;}

  // Include a waypoint value that has been typed but not yet committed with the
  // smaller per-waypoint Save button.
  const currentTrajectory=trajs.find(item=>item.objectId===selObj);
  const xInput=document.getElementById('wpx');
  const yInput=document.getElementById('wpy');
  if(currentTrajectory?.frames?.length&&xInput?.value!==''&&yInput?.value!==''){
    const cx=Number(xInput.value);
    const cy=Number(yInput.value);
    if(Number.isFinite(cx)&&Number.isFinite(cy)){
      const frameIndex=Math.min(frame,currentTrajectory.frames.length-1);
      const point=currentTrajectory.frames[frameIndex];
      point.cx=cx;
      point.cy=cy;
      point.x=cx-point.w/2;
      point.y=cy-point.h/2;
      point.isKeyframe=true;
      interpolateTrajectory(currentTrajectory);
      await dbP('trajectories',currentTrajectory);
    }
  }

  const semantic=_currentSemanticResult();
  const trajectories=_currentTrajectoryResult();
  if(!Object.keys(semantic).length){toast('No semantic assignments to save',{critical:true});return;}
  if(!Object.keys(trajectories).length){toast('No trajectory data to save',{critical:true});return;}

  const promptId=(typeof curPromptId==='string'&&/^[A-Za-z0-9_-]+$/.test(curPromptId))?curPromptId:'default';
  if(button){button.disabled=true;button.textContent='Saving…';}
  let saved=false;
  try{
    const semanticResponse=await fetch('/api/save_semantic',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({sketch_name:cur.name,prompt_id:promptId,semantic}),
    });
    const semanticData=await semanticResponse.json().catch(()=>({}));
    if(!semanticResponse.ok) throw new Error(semanticData.detail||'Failed to save semantic file');

    const trajectoryResponse=await fetch('/api/save_traj',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({sketch_name:cur.name,prompt_id:promptId,trajectories}),
    });
    const trajectoryData=await trajectoryResponse.json().catch(()=>({}));
    if(!trajectoryResponse.ok) throw new Error(trajectoryData.detail||'Failed to save trajectory file');

    saved=true;
    toast(`Saved ${cur.name}_semantic.txt and ${cur.name}_traj.txt`);
  }catch(error){
    console.error('[saveResultsToProcessed]',error);
    toast(`Save failed: ${error?.message||error}`,{critical:true});
  }finally{
    if(button){
      button.disabled=false;
      button.textContent=saved?'Saved ✓':'Save results';
      if(saved) setTimeout(()=>{button.textContent='Save results';},1800);
    }
  }
}

function renderPList(){
  const pcount=document.getElementById('pcount');
  if(pcount) pcount.textContent=curVariants.length;
  const list=document.getElementById('plist');
  if(!list) return;
  list.innerHTML=curVariants.length?curVariants.map(v=>`<div class="variant-item ${v.id===curPromptId?'act':''}" onclick="switchVariant('${v.id}')"><div class="variant-text">${v.label}</div></div>`).join(''):'<div class="empty">No variants yet</div>';
}
async function addPromptManual(){const txt=document.getElementById('aiPrompt').value.trim();if(!txt||!cur){toast('Enter text and load sketch');return;}const p={id:uid(),sketchId:cur.id,type:selObj?'node':'global',text:txt,objectIds:selObj?[selObj]:[]};await dbP('prompts',p);prompts.push(p);renderPList();toast('Prompt added');}

function buildTicks(){const el=document.getElementById('tlticks');if(!el) return;const step=Math.max(1,Math.floor(totalF/8));let html='';for(let i=0;i<totalF;i+=step){const pct=(i/(totalF-1))*100;html+=`<span style="position:absolute;left:${pct}%;transform:translateX(-50%);font-family:var(--font-mono);font-size:9px;color:var(--txt3)">${i}</span>`;}el.innerHTML=html;}
function updateTrajectoryFrameControl(){
  const slider=document.getElementById('trajFrameSlider');
  const count=document.getElementById('trajFrameCount');
  if(slider){slider.max=Math.max(0,totalF-1);slider.value=frame;slider.style.setProperty('--frame-progress',`${totalF>1?(frame/(totalF-1))*100:0}%`);}
  if(count) count.textContent=`${String(frame+1).padStart(2,'0')} / ${String(totalF).padStart(2,'0')}`;
}
function _syncPlaybackButtons(){
  const trajectoryPlaying=!!playIv&&framePlaybackContext==='trajectory';
  const trajectoryButton=document.getElementById('trajectoryPlayBtn');
  if(trajectoryButton){
    trajectoryButton.classList.toggle('is-playing',trajectoryPlaying);
    trajectoryButton.setAttribute('aria-label',trajectoryPlaying?'Pause trajectory preview':'Play trajectory preview');
    trajectoryButton.title=trajectoryPlaying?'Pause trajectory preview':'Play trajectory preview';
    trajectoryButton.innerHTML=trajectoryPlaying
      ? '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6.2 5h2.4v10H6.2zM11.4 5h2.4v10h-2.4z" fill="currentColor"/></svg>'
      : '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M7 5.2 14 10l-7 4.8Z" fill="currentColor"/></svg>';
  }
  const timelineButton=document.getElementById('playbtn');
  const renderPlaying=!!playIv&&framePlaybackContext==='render';
  if(timelineButton){
    timelineButton.classList.toggle('is-playing',renderPlaying);
    timelineButton.setAttribute('aria-label',renderPlaying?'Pause render preview':'Play render preview');
    timelineButton.title=renderPlaying?'Pause render preview':'Play render preview';
    timelineButton.innerHTML=renderPlaying
      ? '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6.2 5h2.4v10H6.2zM11.4 5h2.4v10h-2.4z" fill="currentColor"/></svg>'
      : '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M7 5.2 14 10l-7 4.8Z" fill="currentColor"/></svg>';
  }
}
function stopFramePlayback(){
  if(playIv) clearInterval(playIv);
  playIv=null;
  framePlaybackContext=null;
  _syncPlaybackButtons();
}
function pauseTrajectoryPlayback(){
  if(framePlaybackContext==='trajectory') stopFramePlayback();
}
function pauseRenderPlayback(){
  if(framePlaybackContext==='render') stopFramePlayback();
}
function _startFramePreview(context){
  stopFramePlayback();
  const correctStage=context==='trajectory'
    ? document.body.dataset.stage==='traj'&&(!_controlledAutoActive()||autoTrajectoryVisible)
    : document.body.dataset.stage==='anim'&&renderStageState==='preview';
  if(totalF<=1||!correctStage) return;
  const loops=context==='render';
  const intervalMs=loops?STAGE_5_FRAME_INTERVAL_MS:AUTO_FRAME_INTERVAL_MS;
  if(frame>=totalF-1) seekFrame(0);
  framePlaybackContext=context;
  playIv=setInterval(()=>{
    if(frame>=totalF-1){
      if(loops){ seekFrame(0); return; }
      stopFramePlayback();
      return;
    }
    seekFrame(frame+1);
    if(!loops&&frame>=totalF-1) stopFramePlayback();
  },intervalMs);
  _syncPlaybackButtons();
}
function startTrajectoryPlayback(){
  _startFramePreview('trajectory');
}
function toggleTrajectoryPlayback(){
  if(framePlaybackContext==='trajectory'){stopFramePlayback();return;}
  startTrajectoryPlayback();
}
function manualSeekFrame(value){
  if(framePlaybackContext==='trajectory'||framePlaybackContext==='render') stopFramePlayback();
  seekFrame(value);
}
function seekFrame(value){
  frame=Math.max(0,Math.min(value,totalF-1));
  const timeline=document.getElementById('fs');if(timeline){timeline.max=Math.max(0,totalF-1);timeline.value=frame;timeline.style.setProperty('--frame-progress',`${totalF>1?(frame/(totalF-1))*100:0}%`);}
  const display=document.getElementById('fdis');if(display) display.textContent=`${String(frame+1).padStart(2,'0')} / ${String(totalF).padStart(2,'0')}`;
  updateTrajectoryFrameControl();renderTF();redraw();
}
function togglePlay(){
  if(framePlaybackContext==='render'){stopFramePlayback();return;}
  _startFramePreview('render');
}
function switchRP(name){
  const names=['objects','trajectory','strokes'];
  if(!names.includes(name)) return;
  if(_controlledAutoActive()&&document.body.dataset.stage==='segment'&&name==='strokes'&&autoAgentPhase!=='ready') return;
  const tabbar=document.querySelector('.tabbar');
  if(tabbar&&(name==='objects'||name==='strokes')) tabbar.dataset.active=name;
  document.querySelectorAll('.tab[data-panel]').forEach(b=>{
    const active=b.dataset.panel===name;b.classList.toggle('act',active);b.setAttribute('aria-selected',String(active));
  });
  names.forEach(n=>{
    const pane=document.getElementById('rp-'+n);
    if(!pane) return;
    const active=n===name;
    pane.classList.toggle('act',active);
    pane.setAttribute('aria-hidden',String(!active));
  });
  const right=document.getElementById('rightPanel');
  if(right){
    right.classList.toggle('tabs-strokes',name==='strokes');
    right.classList.toggle('tabs-objects',name==='objects');
    if(name==='trajectory'){right.classList.remove('panel-shift');void right.offsetWidth;right.classList.add('panel-shift');}
  }
  if(name==='trajectory'){
    setTool('traj');
    const objSelect=document.getElementById('trajObjSelect');
    if(objSelect) objSelect.innerHTML='<option value="__none__">— select an object —</option>'+objects.filter(o=>!o.isBackground).map(o=>`<option value="${o.id}" ${o.id===selObj?'selected':''}>${escapeHtml(o.name)}</option>`).join('');
  }else if(name==='objects') setTool(_controlledAutoActive()?'select':(selObj?'assign':'select'));
  else setTool('select');
  if(cur) redraw();
}

function expSemantic(){if(!cur) return;const lines=objects.filter(o=>!o.isBackground).map(o=>{const ids=assigns.filter(a=>a.objectId===o.id).map(a=>a.strokeId).sort((a,b)=>a-b);return ids.length?`${o.name}\t${ids.join(',')}`:null;}).filter(Boolean);dl(cur.name+'_semantic.txt',lines.join('\n'));toast('Exported _semantic.txt');}
function expBBox(){if(!cur) return;const lines=objects.filter(o=>!o.isBackground).map(o=>{const b=getObjCenter(o.id);if(!b) return null;return `${o.name}\t[${(b.minX/TRAJ_SCALE).toFixed(2)},${(b.minY/TRAJ_SCALE).toFixed(2)},${(b.w/TRAJ_SCALE).toFixed(2)},${(b.h/TRAJ_SCALE).toFixed(2)}]`;}).filter(Boolean);dl(cur.name+'_bbox.txt',lines.join('\n'));toast('Exported _bbox.txt');}
function expTraj(){if(!cur) return;const lines=trajs.map(t=>{const o=objects.find(o=>o.id===t.objectId);if(!o) return null;const dx=t.snapOffsetX||0,dy=t.snapOffsetY||0;const pts=t.frames.map(f=>`[${((f.cx-dx-f.w/2)/TRAJ_SCALE).toFixed(2)},${((f.cy-dy-f.h/2)/TRAJ_SCALE).toFixed(2)},${(f.w/TRAJ_SCALE).toFixed(2)},${(f.h/TRAJ_SCALE).toFixed(2)}]`).join(',');return `${o.name}\t${pts}`;}).filter(Boolean);dl(cur.name+'_traj.txt',lines.join('\n'));toast('Exported _traj.txt');}
function dl(name,content){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([content],{type:'text/plain'}));a.download=name;a.click();}

async function saveAll(){
  if(!cur){toast('No sketch selected');return;}
  // Manual mode never creates a prompt variant; the backend ignores prompt_id anyway.
  if(!curPromptId) curPromptId='default';

  // The Stage 5 Render click is the single authoring-timer stop point.
  _saveWorkflowTiming();
  logEvent('render_click',{});
  stopSession();

  // Save semantic + traj vào DB trước
  await dbP('sketches', cur);

  // Lưu tạm để dùng sau khi user nhấn Start Render
  window._pendingSaveAll = true;

  // Reset progress bar
  document.getElementById('raProgressWrap').style.display = 'none';
  document.getElementById('raProgressFill').style.width = '0%';
  document.getElementById('raProgressFill').style.background = 'var(--yellow-dark)';
  document.getElementById('raProgressPct').textContent = '0%';
  document.getElementById('raProgressLabel').textContent = 'Starting...';
  document.getElementById('raStartBtn').disabled = false;
  document.getElementById('raStartBtn').textContent = '▶ Start Render';
  document.getElementById('raCancelBtn').textContent = 'Cancel';

  document.getElementById('renderArgsModal').classList.add('show');
}

async function showInstModal(){try{const resp=await fetch('/api/instructions');const data=await resp.json();document.getElementById('instDecomp').value=data.decomp;document.getElementById('instTraj').value=data.traj;document.getElementById('instModal').classList.add('show');}catch(err){toast('Failed to load instructions');}}
function hideInstModal(){document.getElementById('instModal').classList.remove('show');}
async function saveInstructions(){const decomp=document.getElementById('instDecomp').value;const traj=document.getElementById('instTraj').value;try{const resp=await fetch('/api/instructions',{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({decomp,traj})});if(resp.ok){toast('Instructions updated!');hideInstModal();}else throw new Error('Failed to save');}catch(err){toast('Error saving: '+err.message);}}

// ══════════════════════════════════════════════════════════════
//  DECOMP EDIT MODAL LOGIC
// ══════════════════════════════════════════════════════════════
let decompDragChipData = null;
let decompPromptCounter = 0;

function openDecompEditModal() {
  if(!cur) { toast('Load a sketch first.'); return; }
  const listEl = document.getElementById('decompPromptList');
  listEl.innerHTML = '';
  // Load AI prompts to edit, if none load an empty row
  const currentPrompts = prompts.filter(p => p._ai); 
  
  renderDecompPool();
  
  if (currentPrompts.length === 0) {
    addDecompPromptRow(); 
  } else {
    currentPrompts.forEach(p => {
       const rowId = 'drow_' + (++decompPromptCounter);
       listEl.appendChild(createDecompPromptRowEl(rowId, p.text, p.objectIds));
    });
  }
  document.getElementById('decompEditModal').classList.add('show');
}

function closeDecompEditModal() {
  document.getElementById('decompEditModal').classList.remove('show');
}

function renderDecompPool() {
  const poolEl = document.getElementById('decompObjectPool');
  poolEl.innerHTML = '';
  objects.filter(o => !o.isBackground).forEach(o => {
     poolEl.appendChild(createDecompChipEl(o.name, 'pool', true));
  });
}

async function addToDecompPool() {
  const input = document.getElementById('newDecompObjInput');
  let name = input.value.trim().replace(/\s+/g,'_');
  if(!name) return;
  const oid = 'obj_' + uid();
  const color = COLS[objects.length % COLS.length];
  objects.push({id:oid, name, color, isBackground:false, sketchId:cur.id});
  await dbP('assignments', {id:'meta_'+oid, sketchId:cur.id, _type:'ometa', objectId:oid, name, color, isBackground:false});
  
  // Update UI
  renderDecompPool();
  renderObjList();
  renderTF();
  populateRtgt();
  input.value = '';
}

function createDecompPromptRowEl(rowId, text, objectIds=[]) {
  const div = document.createElement('div');
  div.className = 'decomp-row';
  div.id = rowId;
  
  const header = document.createElement('div');
  header.style.display = 'flex';
  header.style.justifyContent = 'space-between';
  header.style.marginBottom = '6px';
  header.innerHTML = `<span style="font-size:13px;color:var(--txt3);font-weight:700;text-transform:uppercase;letter-spacing:1px;">Sentence</span>
      <button class="obj-del" onclick="document.getElementById('${rowId}').remove()" title="Delete Sentence"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/></svg></button>`;
      
  const textarea = document.createElement('textarea');
  textarea.value = text || '';
  textarea.placeholder = 'e.g. A butterfly hovers above a flower.';
  textarea.className = 'd-prompt-text';
  
  const dropzone = document.createElement('div');
  dropzone.className = 'decomp-dropzone';
  dropzone.id = rowId + '_drop';
  dropzone.setAttribute('ondragover', 'decompAllowDrop(event)');
  dropzone.setAttribute('ondrop', 'decompDropInRow(event, "'+rowId+'_drop")');
  
  if(objectIds && objectIds.length) {
     objectIds.forEach(oid => {
        const o = objects.find(ob => ob.id === oid);
        if(o) dropzone.appendChild(createDecompChipEl(o.name, dropzone.id, false));
     });
  }
  
  div.appendChild(header);
  div.appendChild(textarea);
  div.appendChild(dropzone);
  return div;
}

function addDecompPromptRow() {
  const rowId = 'drow_' + (++decompPromptCounter);
  document.getElementById('decompPromptList').appendChild(createDecompPromptRowEl(rowId, '', []));
  setTimeout(() => {
    const list = document.getElementById('decompPromptList');
    list.scrollTop = list.scrollHeight;
  }, 50);
}

function createDecompChipEl(objName, sourceId, isPoolEntry) {
  const chip = document.createElement('div');
  chip.className = 'decomp-chip';
  chip.dataset.objname = objName;
  chip.dataset.source = sourceId;
  chip.setAttribute('draggable', 'true');
  chip.setAttribute('ondragstart', 'decompDragStart(event)');
  chip.id = 'chip_' + uid();
  
  let o = objects.find(ox => ox.name.toLowerCase() === objName.toLowerCase());
  let color = o ? o.color : '#999';
  
  chip.innerHTML = `<span style="width:10px;height:10px;border-radius:2px;background:${color}; display:inline-block;"></span> ${objName}`;
  if(!isPoolEntry) {
     chip.innerHTML += `<span class="del" onclick="this.parentElement.remove()" style="margin-left:2px;display:flex;">✖</span>`;
  }
  return chip;
}

function decompDragStart(ev) {
  decompDragChipData = {
    objName: ev.target.dataset.objname,
    source: ev.target.dataset.source
  };
}

function decompAllowDrop(ev) {
  ev.preventDefault();
  const dz = ev.currentTarget;
  dz.classList.add('dragover');
}
document.addEventListener('dragover', (e) => {
   if (e.target.classList && e.target.classList.contains('decomp-dropzone')) return;
   document.querySelectorAll('.decomp-dropzone').forEach(el => el.classList.remove('dragover'));
});

function decompDropInRow(ev, dropzoneId) {
  ev.preventDefault();
  const dz = document.getElementById(dropzoneId);
  dz.classList.remove('dragover');
  if(!decompDragChipData) return;
  const name = decompDragChipData.objName;
  dz.appendChild(createDecompChipEl(name, dz.id, false));
}

function decompDropInPool(ev) { ev.preventDefault(); }

async function saveDecompEdit() {
  const rows = document.querySelectorAll('.decomp-row');
  const payloadPrompts = [];
  
  for(let row of rows) {
     const text = row.querySelector('.d-prompt-text').value.trim();
     if(!text) continue;
     const chips = row.querySelectorAll('.decomp-chip');
     const names = Array.from(chips).map(c => c.dataset.objname);
     payloadPrompts.push({text: text, objects: names});
  }
  
  if(payloadPrompts.length === 0) {
      toast("Please add at least one prompt with some text"); 
      return;
  }
  
  try {
     const resp = await fetch('/api/save_decomp_prompts', {
         method: 'POST',
         headers: {'Content-Type': 'application/json'},
         body: JSON.stringify({
             sketch_name: cur.name,
             prompts: payloadPrompts
         })
     });
     const data = await resp.json();
     if(!resp.ok) throw new Error(data.detail || 'Failed to save');
     
     const oldPs = await dbA('prompts','sketchId',cur.id);
     for(const p of oldPs.filter(p=>p._ai)) await dbD('prompts',p.id);
     prompts = prompts.filter(p=>!p._ai);
     
     for(let p of payloadPrompts) {
        const oids = p.objects.map(n => {
           let o = objects.find(ob => ob.name.toLowerCase() === n.toLowerCase());
           return o ? o.id : null;
        }).filter(Boolean);
        const np={id:uid(), sketchId:cur.id, type:'node', text:p.text, objectIds:oids, _ai:true};
        await dbP('prompts', np);
        prompts.push(np);
     }
     
     closeDecompEditModal();
     toast('Decomp prompts saved successfully!');
  } catch(e) {
     toast(e.message);
  }
}

(async()=>{
  initializeLanguage();
  await initDB();await loadSketches();
  await loadStudyConfig();
  if(window.OSStudy){ await OSStudy.init(); }
  document.body.classList.toggle('study-mode', !!window.OSStudy?.enabled);
  _allFolders = Array.isArray(SERVER_PROCESSED_FOLDERS)?SERVER_PROCESSED_FOLDERS:[];
  setNotifications(notificationsEnabled);
  applyMode();
  renderSketchPicker();
  await loadPreprocessed();
  setStep('draw');
  showEmptyCanvas();
  renderVariantBar();

  // ?task=<id>&pid=<participant> opens the Start Task gate
  const qs = new URLSearchParams(location.search);
  const taskId = qs.get('task');
  if(taskId){
    const t = (studyConfig.tasks||[]).find(x=>x.id===taskId);
    if(t) showStartTaskGate(t, qs.get('pid')||'');
  }
})();
