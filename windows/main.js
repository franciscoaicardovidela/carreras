const {app,BrowserWindow}=require('electron');
app.commandLine.appendSwitch('force_high_performance_gpu');
app.commandLine.appendSwitch('ignore-gpu-blocklist');
app.whenReady().then(()=>{
  const w=new BrowserWindow({width:1280,height:720,autoHideMenuBar:true,backgroundColor:'#87c9f0',title:'Turbo Circuito'});
  w.removeMenu();w.setFullScreen(true);
  w.webContents.on('before-input-event',(e,i)=>{if(i.type==='keyDown'&&i.key==='F11')w.setFullScreen(!w.isFullScreen())});
  w.loadFile('index.html');
});
app.on('window-all-closed',()=>app.quit());
