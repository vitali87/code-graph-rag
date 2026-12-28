package lib

type Named interface{ Label() string }
type Parent struct{}

func (v *Parent) Label() string { return "parent" }

type Other struct{}

func (v Other) Label() string { return "other" }
