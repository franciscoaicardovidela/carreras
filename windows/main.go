// Turbo Circuito: extrae el juego y lo abre en una ventana propia (Edge en modo aplicación).
package main

import (
	_ "embed"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

//go:embed index.html
var page []byte

//go:embed three.min.js
var engine []byte

func main() {
	dir := filepath.Join(os.TempDir(), "TurboCircuito")
	if os.MkdirAll(dir, 0o755) != nil {
		return
	}
	index := filepath.Join(dir, "index.html")
	if os.WriteFile(index, page, 0o644) != nil || os.WriteFile(filepath.Join(dir, "three.min.js"), engine, 0o644) != nil {
		return
	}
	url := "file:///" + strings.ReplaceAll(filepath.ToSlash(index), " ", "%20")
	for _, base := range []string{os.Getenv("ProgramFiles(x86)"), os.Getenv("ProgramFiles")} {
		edge := filepath.Join(base, "Microsoft", "Edge", "Application", "msedge.exe")
		if _, err := os.Stat(edge); err == nil && exec.Command(edge, "--app="+url, "--start-maximized").Start() == nil {
			return
		}
	}
	exec.Command("rundll32", "url.dll,FileProtocolHandler", index).Start()
}
