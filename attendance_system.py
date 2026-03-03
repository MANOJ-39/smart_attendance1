"""
Attendance System - Marks each student ONCE only during the window
"""
import os, cv2, pickle, numpy as np
import face_recognition
from datetime import datetime, time
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

ENCODINGS_FILE   = "encodings/encodings.pkl"
ATTENDANCE_FILE  = "attendance/attendance.xlsx"
ATTENDANCE_START = time(17, 45)
ATTENDANCE_END   = time(18, 30)
TOLERANCE        = 0.5
CAMERA_INDEX     = 0


def load_encodings():
    if not os.path.exists(ENCODINGS_FILE):
        raise FileNotFoundError("Run encode_faces.py first.")
    with open(ENCODINGS_FILE, "rb") as f:
        data = pickle.load(f)
    return data["encodings"], data["names"]


def in_window():
    return ATTENDANCE_START <= datetime.now().time() <= ATTENDANCE_END


def today():
    return datetime.now().strftime("%d-%m-%Y")


def setup_excel():
    os.makedirs("attendance", exist_ok=True)
    if os.path.exists(ATTENDANCE_FILE):
        return load_workbook(ATTENDANCE_FILE)
    wb = Workbook()
    if "Sheet" in wb.sheetnames:
        del wb["Sheet"]
    return wb


def create_sheet(wb, name):
    if name in wb.sheetnames:
        return wb[name]
    ws = wb.create_sheet(title=name)
    hfill = PatternFill("solid", start_color="1F4E79")
    hfont = Font(bold=True, color="FFFFFF", name="Arial", size=11)
    ca    = Alignment(horizontal="center", vertical="center")
    b     = Border(left=Side(style="thin"), right=Side(style="thin"),
                   top=Side(style="thin"),  bottom=Side(style="thin"))
    for col, h in enumerate(["#", "Student Name", "Time", "Status"], 1):
        c = ws.cell(row=1, column=col, value=h)
        c.font = hfont; c.fill = hfill; c.alignment = ca; c.border = b
    ws.column_dimensions["A"].width = 6
    ws.column_dimensions["B"].width = 28
    ws.column_dimensions["C"].width = 18
    ws.column_dimensions["D"].width = 14
    ws.row_dimensions[1].height = 22
    return ws


def write_all_records(ws, all_students, present_map, sheet_name):
    present_fill = PatternFill("solid", start_color="C6EFCE")
    absent_fill  = PatternFill("solid", start_color="FFC7CE")
    present_font = Font(bold=True, color="006100", name="Arial", size=10)
    absent_font  = Font(bold=True, color="9C0006", name="Arial", size=10)
    name_font    = Font(name="Arial", size=10)
    b            = Border(left=Side(style="thin"), right=Side(style="thin"),
                          top=Side(style="thin"),  bottom=Side(style="thin"))
    ca = Alignment(horizontal="center", vertical="center")
    la = Alignment(horizontal="left",   vertical="center")

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.value = None
            cell.fill  = PatternFill(fill_type=None)

    for i, name in enumerate(sorted(all_students), 2):
        is_present = name in present_map
        status     = "PRESENT" if is_present else "ABSENT"
        time_val   = present_map[name] if is_present else "-"
        sfill      = present_fill if is_present else absent_fill
        sfont      = present_font if is_present else absent_font

        ws.cell(row=i, column=1, value=i-1).border = b
        ws.cell(row=i, column=1).alignment = ca

        nc = ws.cell(row=i, column=2, value=name)
        nc.font = name_font; nc.border = b; nc.alignment = la

        tc = ws.cell(row=i, column=3, value=time_val)
        tc.font = name_font; tc.border = b; tc.alignment = ca

        sc = ws.cell(row=i, column=4, value=status)
        sc.font = sfont; sc.fill = sfill; sc.border = b; sc.alignment = ca

    sr = len(all_students) + 3
    present_count = len(present_map)
    absent_count  = len(all_students) - present_count
    ws.cell(row=sr, column=1, value="SUMMARY").font = Font(bold=True, name="Arial")
    ws.cell(row=sr, column=2, value=f"Date: {sheet_name}").font = Font(bold=True, name="Arial")
    ws.cell(row=sr, column=3, value=f"Present: {present_count}").font = Font(bold=True, color="006100", name="Arial")
    ws.cell(row=sr, column=4, value=f"Absent: {absent_count}").font   = Font(bold=True, color="9C0006", name="Arial")


def safe_save(wb, filepath):
    import time as t
    for attempt in range(5):
        try:
            wb.save(filepath)
            return True
        except PermissionError:
            t.sleep(2)
    backup = filepath.replace(".xlsx", f"_backup_{datetime.now().strftime('%H%M%S')}.xlsx")
    wb.save(backup)
    return False


def run():
    known_enc, known_names = load_encodings()
    all_students = set(known_names)

    # present_map  : name -> time string (LOCKED - never updated once set)
    # marked_lock  : set of names that are permanently marked for today
    present_map  = {}
    marked_lock  = set()

    wb         = setup_excel()
    sheet_name = today()
    ws         = create_sheet(wb, sheet_name)
    safe_save(wb, ATTENDANCE_FILE)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        locs  = face_recognition.face_locations(rgb)
        encs  = face_recognition.face_encodings(rgb, locs)
        now   = datetime.now()
        win   = in_window()

        for enc, loc in zip(encs, locs):
            matches = face_recognition.compare_faces(known_enc, enc, tolerance=TOLERANCE)
            dists   = face_recognition.face_distance(known_enc, enc)
            name    = "Unknown"
            if True in matches:
                best = int(np.argmin(dists))
                if matches[best]:
                    name = known_names[best]

            top, right, bottom, left = [v * 4 for v in loc]

            # Mark PRESENT only if:
            # 1. Known student
            # 2. Inside attendance window
            # 3. NOT already locked (never marked before today)
            if name != "Unknown" and win and name not in marked_lock:
                present_map[name] = now.strftime("%I:%M:%S %p")
                marked_lock.add(name)          # Lock permanently - no future updates
                write_all_records(ws, all_students, present_map, sheet_name)
                safe_save(wb, ATTENDANCE_FILE)

            if name in marked_lock:
                color, tag = (0, 255, 0), "PRESENT"
            elif name == "Unknown":
                color, tag = (0, 0, 255), "Unknown"
            else:
                color, tag = (255, 165, 0), "ABSENT"

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom-30), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, f"{name} ({tag})", (left+5, bottom-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        sc  = (0, 200, 0) if win else (0, 0, 200)
        txt = f"Window: {'OPEN' if win else 'CLOSED'}  |  {sheet_name}  |  Present: {len(marked_lock)}"
        cv2.putText(frame, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, sc, 2)

        if not os.access(ATTENDANCE_FILE, os.W_OK) and os.path.exists(ATTENDANCE_FILE):
            cv2.putText(frame, "WARNING: Close attendance.xlsx in Excel!",
                        (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

        cv2.imshow("Attendance System", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    # Final save - write everyone including absent students
    write_all_records(ws, all_students, present_map, sheet_name)
    safe_save(wb, ATTENDANCE_FILE)


if __name__ == "__main__":
    run()
