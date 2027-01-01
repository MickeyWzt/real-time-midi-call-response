CREATE TABLE `accounts` (
	`owner` text PRIMARY KEY NOT NULL,
	`alias` text NOT NULL,
	`created` integer NOT NULL
);
--> statement-breakpoint
CREATE TABLE `works` (
	`owner` text NOT NULL,
	`id` text NOT NULL,
	`title` text NOT NULL,
	`created` integer NOT NULL,
	`duration` integer NOT NULL,
	`bpm` integer NOT NULL,
	`variant` text NOT NULL,
	`human` integer NOT NULL,
	`ai` integer NOT NULL,
	`starred` integer DEFAULT 0 NOT NULL,
	`take` text NOT NULL,
	`midi` blob NOT NULL,
	PRIMARY KEY(`owner`, `id`),
	FOREIGN KEY (`owner`) REFERENCES `accounts`(`owner`) ON UPDATE no action ON DELETE cascade
);
--> statement-breakpoint
CREATE INDEX `works_by_owner_date` ON `works` (`owner`,`created`);