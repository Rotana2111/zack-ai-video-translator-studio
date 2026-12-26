; Inno Setup 6 Script — Zack AI Video Translator Studio V3 Professional Edition Windows Installer
; Installs a completely standalone Windows 10/11 desktop app (no Python or source code required).
; Multi-GB AI models (VoxCPM2, Whisper) download externally on first use or via Settings -> Model Manager.

#define MyAppName "Zack AI Video Translator Studio V3"
#define MyAppVersion "3.0.0"
#define MyAppPublisher "Zack AI Studio"
#define MyAppExeName "ZackAIVideoTranslatorStudio.exe"

[Setup]
AppId={{7A9B2C4E-8F1D-4D3A-9C1B-5F0E3A2D8E91}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\ZackAIVideoTranslatorStudio
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
SetupIconFile=studio\web\assets\app.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
OutputDir=dist_installer
OutputBaseFilename=ZackAIVideoTranslatorStudio_Setup_v3.0
Compression=lzma2/fast
SolidCompression=no
DiskSpanning=yes
DiskSliceSize=max
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "dist\ZackAIVideoTranslatorStudio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
