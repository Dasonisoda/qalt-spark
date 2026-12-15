Option Explicit
Dim shell, fs, py
Set shell = CreateObject("WScript.Shell")
Set fs = CreateObject("Scripting.FileSystemObject")
shell.CurrentDirectory = fs.GetParentFolderName(WScript.ScriptFullName)
If fs.FileExists(".venv\Lib\site-packages\numpy\__init__.py") And fs.FileExists(".venv\Scripts\pythonw.exe") Then
    py = ".venv\Scripts\pythonw.exe"
ElseIf fs.FileExists("eagle\.venv\Scripts\pythonw.exe") Then
    py = "eagle\.venv\Scripts\pythonw.exe"
ElseIf fs.FileExists(".venv\Scripts\pythonw.exe") Then
    py = ".venv\Scripts\pythonw.exe"
Else
    py = "pythonw.exe"
End If
shell.Run """" & py & """ ""src\tray.py""", 0, False
