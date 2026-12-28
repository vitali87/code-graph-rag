package main

import (
	"fmt"
	"os"
	"sample.org/demo/lib"
)

func Describe(arg *lib.Parent) string { return arg.Label() }
func Another(arg lib.Other) string    { return arg.Label() }
func Report() {
	val := os.Getenv("API")
	fmt.Println(val)
}
func Safe() {
	_ = os.Getenv("DISCARDED")
	fmt.Println("constant")
}
func main() { Report() }
