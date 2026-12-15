; Inno Setup recipe for the Squirrel Scanner installer.
; build_app_exe.bat runs this after PyInstaller, giving one file to share:
;   dist\SquirrelScanner-Setup-<version>.exe
; Installs for the current user only (no admin rights needed), adds a Start menu
; entry (and a desktop icon if ticked), and can be removed from Settings > Apps.

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{998CFFCF-47A3-4EFC-B2D1-AF91BF054092}
AppName=Squirrel Scanner
AppVersion={#AppVersion}
AppVerName=Squirrel Scanner {#AppVersion}
AppPublisher=Rollins Edeh
DefaultDirName={autopf}\Squirrel Scanner
DefaultGroupName=Squirrel Scanner
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=SquirrelScanner-Setup-{#AppVersion}
SetupIconFile=..\squirrel.ico
UninstallDisplayIcon={app}\SquirrelScanner.exe
UninstallDisplayName=Squirrel Scanner
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "Create a desktop icon"; GroupDescription: "Shortcuts:"

[Files]
; The whole PyInstaller folder, model(s) included.
Source: "..\dist\SquirrelScanner\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; An update replaces the old program files (settings and results are kept elsewhere).
Type: filesandordirs; Name: "{app}\_internal"

[Icons]
Name: "{group}\Squirrel Scanner"; Filename: "{app}\SquirrelScanner.exe"
Name: "{autodesktop}\Squirrel Scanner"; Filename: "{app}\SquirrelScanner.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\SquirrelScanner.exe"; Description: "Open Squirrel Scanner now"; Flags: nowait postinstall skipifsilent
