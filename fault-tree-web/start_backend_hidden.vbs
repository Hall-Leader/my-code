Option Explicit
' ============================================================
'  Start Fault Tree Web backend silently (Windows logon).
'  Fixes review item 13: no hard-coded user path / Python version.
'  Search order:
'    1) <project>\venv\Scripts\python.exe
'    2) <project>\python\python.exe   (bundled offline interpreter)
'    3) python.exe / pythonw.exe found on PATH
'  Project root = the folder containing this script.
'  The console window is hidden; launcher/startup errors are written to
'  <project>\logs\backend.log (pythonw.exe cannot write to a log, so
'  python.exe is preferred when both exist).
' ============================================================
Dim shell, fso, base, logDir, logFile, candidates, i, pythonExe, cmdLine

Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")

base = fso.GetParentFolderName(WScript.ScriptFullName)
logDir = base & "\logs"
logFile = logDir & "\backend.log"

If Not fso.FolderExists(logDir) Then
    On Error Resume Next
    fso.CreateFolder logDir
    On Error GoTo 0
End If

candidates = Array(base & "\venv\Scripts\python.exe", base & "\python\python.exe")
pythonExe = ""

For i = 0 To UBound(candidates)
    If fso.FileExists(candidates(i)) Then
        pythonExe = candidates(i)
        Exit For
    End If
Next

If pythonExe = "" Then pythonExe = FindOnPath("python.exe")
If pythonExe = "" Then pythonExe = FindOnPath("pythonw.exe")

If pythonExe = "" Then
    MsgBox "Python was not found." & vbCrLf & _
           "Please install Python 3.10+ or run start-server.bat first.", _
           vbExclamation, "Fault Tree Web"
    WScript.Quit 1
End If

shell.CurrentDirectory = base
' cmd /c ""<python>" "<run.py>" >> "<log>" 2>&1"
cmdLine = "cmd /c " & Chr(34) & Chr(34) & pythonExe & Chr(34) & " " & _
          Chr(34) & base & "\run.py" & Chr(34) & _
          " >> " & Chr(34) & logFile & Chr(34) & " 2>&1" & Chr(34)
shell.Run cmdLine, 0, False

' 在 PATH 中查找可执行文件（不弹出控制台窗口）
Function FindOnPath(exeName)
    Dim pathVar, parts, i, candidate
    FindOnPath = ""
    pathVar = shell.ExpandEnvironmentStrings("%PATH%")
    parts = Split(pathVar, ";")
    For i = 0 To UBound(parts)
        If Trim(parts(i)) <> "" Then
            candidate = Trim(parts(i)) & "\" & exeName
            If fso.FileExists(candidate) Then
                FindOnPath = candidate
                Exit Function
            End If
        End If
    Next
End Function
